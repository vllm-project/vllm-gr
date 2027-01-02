#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run one merged history-and-candidate ranking request."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path
from statistics import mean
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("gpu", "npu"),
        default="gpu",
        help="Target accelerator type",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Converted HSTU model directory",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Sequence CSV itself, for example processed_seqs.csv; not used with --num-users",
    )
    parser.add_argument(
        "--num-users",
        type=int,
        default=0,
        help="Generate this many synthetic users instead of reading --dataset",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the synthetic users; (seed, uid) fixes every request",
    )
    parser.add_argument(
        "--history-length",
        type=int,
        default=1848,
        help="Number of history interactions; prompt tokens are twice this value",
    )
    parser.add_argument("--candidate-length", type=int, default=200)
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of highest-scoring candidates printed per request",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--uid",
        type=int,
        help="user_id to build the request from; defaults to the first one in the CSV",
    )
    parser.add_argument(
        "--uids",
        type=_int_list,
        help="Comma-separated user_ids, one request each; every user keeps its own prompt",
    )
    parser.add_argument("--runs", "--repeat", dest="runs", type=int, default=10)
    parser.add_argument(
        "--max-model-len",
        type=int,
        help="Override model context length; defaults to the value in model config",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="Fraction of accelerator memory reserved for the model, KV cache and "
        "graphs, in (0, 1]; lower it when other processes share the device",
    )
    parser.add_argument(
        "--async",
        dest="async_scheduling",
        action="store_true",
        help="Enable vLLM async scheduling (off by default)",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=0,
        help="Untimed warmup batches before the measured runs",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Write the E2E benchmark report as JSON",
    )
    args = parser.parse_args()
    for name in ("history_length", "candidate_length", "batch_size", "runs", "top_k"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_model_len is not None and args.max_model_len <= 0:
        parser.error("--max-model-len must be positive")
    if not 0.0 < args.gpu_memory_utilization <= 1.0:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    if args.warmup_runs < 0:
        parser.error("--warmup-runs must be nonnegative")
    return args


def configure_runtime(args: argparse.Namespace) -> None:
    """Set device selection before importing torch or vLLM."""

    target = "cuda" if args.device == "gpu" else "npu"
    os.environ["VLLM_GR_TARGET_DEVICE"] = target
    os.environ["USE_TF"] = "0"
    if target == "cuda":
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def _config_path(path: Path) -> Path:
    return path / "config.json" if path.is_dir() else path


def _item_vocab_size(config_path: Path) -> int:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    task_config = config.get("task_config", {})
    for embedding in task_config.get("embedding_configs", []):
        if embedding.get("table_name") == "item":
            vocab_size = embedding.get("vocab_size")
            if type(vocab_size) is int and vocab_size > 0:
                return vocab_size
    raise ValueError(
        f"task_config.embedding_configs is missing a positive item table in {config_path}"
    )


def _action_vocab_size(config_path: Path, item_vocab_size: int) -> int:
    """Number of padded action slots above the item vocabulary.

    Actions are encoded as ``item_vocab_size + action``; the model treats the
    offset as a bitmask over ``action_weights``, so only its low bits matter.
    """
    config = json.loads(config_path.read_text(encoding="utf-8"))
    total = config.get("vocab_size")
    if type(total) is int and total > item_vocab_size:
        return total - item_vocab_size
    weights = config.get("action_weights") or [1, 2, 4, 8, 16]
    return 1 << len(weights)


def _model_max_len(config_path: Path) -> int | None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for key in ("max_model_len", "max_seq_len", "max_position_embeddings"):
        value = config.get(key)
        if type(value) is int and value > 0:
            return value
    return None


def _sequence_file(path: Path) -> Path:
    """Require the sequence CSV itself; a directory is never searched."""
    if path.is_dir():
        raise IsADirectoryError(
            f"--dataset must name the sequence CSV, not a directory: {path}; "
            f"pass the file itself, for example {path / 'processed_seqs.csv'}"
        )
    if not path.is_file():
        raise FileNotFoundError(f"sequence CSV not found: {path}")
    return path


def _json_list(value: str) -> list[Any]:
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("expected a JSON list in sequence CSV")
    return parsed


def _int_list(value: str) -> list[int]:
    """Parse a comma-separated integer list from one flag."""
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("expected at least one integer")
    try:
        return [int(part) for part in parts]
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


MAX_SYNTHETIC_USERS = 16
"""Upper bound on --num-users for one device."""

MAX_SYNTHETIC_HISTORY = 10_000
"""Upper bound on --history-length; prompts are twice this."""


def _synthetic_rng(seed: int, uid: int) -> random.Random:
    """Derive one request-local generator from the seed and the uid.

    Hashing instead of seeding with ``seed + uid`` keeps neighbouring users
    from sharing a stream, and SHA-256 keeps the result stable across
    processes, platforms and PYTHONHASHSEED.
    """
    digest = hashlib.sha256(f"{seed}:{uid}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def build_synthetic_requests(
    *,
    num_users: int,
    seed: int,
    history_length: int,
    candidate_length: int,
    item_vocab_size: int,
    uid_start: int = 0,
    action_vocab_size: int = 32,
) -> list[tuple[list[int], dict[str, Any]]]:
    """Build one deterministic request per synthetic user.

    Every user draws its own history items, history actions and candidates
    from a generator keyed by ``(seed, uid)``, so a run needs no dataset
    file and the same arguments always produce the same requests. The
    prompt is interleaved ``[item, action]`` history followed by the
    candidates, exactly as ``load_example_request`` lays out a CSV row.
    """
    if num_users <= 0:
        raise ValueError(f"num_users must be positive, got {num_users}")
    if history_length <= 0 or candidate_length <= 0:
        raise ValueError("history_length and candidate_length must be positive")
    if uid_start < 0:
        raise ValueError(f"uid_start must be non-negative, got {uid_start}")
    if num_users > MAX_SYNTHETIC_USERS:
        raise ValueError(f"num_users must not exceed {MAX_SYNTHETIC_USERS}, got {num_users}")
    if history_length > MAX_SYNTHETIC_HISTORY:
        raise ValueError(
            f"history_length must not exceed {MAX_SYNTHETIC_HISTORY}, got {history_length}"
        )

    requests: list[tuple[list[int], dict[str, Any]]] = []
    for index in range(num_users):
        uid = uid_start + index
        rng = _synthetic_rng(seed, uid)
        history_items = [rng.randrange(item_vocab_size) for _ in range(history_length)]
        history_actions = [rng.randrange(action_vocab_size) for _ in range(history_length)]
        candidates = [rng.randrange(item_vocab_size) for _ in range(candidate_length)]
        prompt_tokens: list[int] = []
        for item, action in zip(history_items, history_actions, strict=True):
            prompt_tokens.extend((item, item_vocab_size + action % action_vocab_size))
        prompt_tokens.extend(candidates)
        gr_params = {
            "uid": [uid],
            "candidate_num": [candidate_length],
        }
        requests.append((prompt_tokens, gr_params))
    return requests


def load_example_request(
    dataset: Path,
    *,
    history_length: int,
    candidate_length: int,
    item_vocab_size: int,
    action_vocab_size: int = 32,
    uid: int | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Build the reference interleaved [item, action] history plus candidates.

    Rows are grouped by ``user_id`` and exactly one user builds the request:
    ``uid`` when given, otherwise the first ``user_id`` in file order.  Once
    that user is selected every row of the other users is skipped, so one
    user's history is never scored against another user's candidates even
    when no ``uid`` was passed.  The selected user stays visible in the
    returned parameters.
    ``action_weights`` is aligned per row: a list is cropped to that row's
    item count or padded with zero, so a short list never borrows the next
    row's actions.  Item ids must fall inside the model item table
    (``0 <= id < item_vocab_size``); an out-of-range id raises instead of
    wrapping into another item.
    """

    selected = uid
    seen: set[int] = set()
    items: list[int] = []
    actions: list[int] = []
    with _sequence_file(dataset).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = {"user_id", "video_id"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                "sequence CSV is missing required columns: " + ", ".join(sorted(missing))
            )
        for row in reader:
            row_uid = int(row.get("user_id", 0))
            seen.add(row_uid)
            if selected is None:
                selected = row_uid
            if row_uid != selected:
                continue
            row_items = [int(value) for value in _json_list(row["video_id"])]
            for item_id in row_items:
                if not 0 <= item_id < item_vocab_size:
                    raise ValueError(
                        f"item id {item_id} is outside the model item table of size "
                        f"{item_vocab_size}; re-run convert_hstu.py with a larger "
                        "--item-vocab-size or use item ids inside the table"
                    )
            raw_actions = row.get("action_weights", "[]")
            row_actions = _json_list(raw_actions) if raw_actions else []
            row_actions = [int(value) for value in row_actions[: len(row_items)]]
            row_actions += [0] * (len(row_items) - len(row_actions))
            items.extend(row_items)
            actions.extend(row_actions)
            if len(items) >= history_length + candidate_length:
                break

    if selected is None or not items:
        if uid is not None and uid not in seen:
            available = ", ".join(str(value) for value in sorted(seen)) or "none"
            raise ValueError(f"sequence CSV has no rows for user_id {uid}; it holds {available}")
        raise ValueError("sequence CSV contains no usable rows")
    actions.extend([0] * (len(items) - len(actions)))
    if len(items) < history_length + candidate_length:
        missing = history_length + candidate_length - len(items)
        items.extend((items[index % len(items)] for index in range(missing)))
        actions.extend([0] * missing)

    prompt_token_ids: list[int] = []
    for item, action in zip(
        items[:history_length],
        actions[:history_length],
        strict=True,
    ):
        prompt_token_ids.extend((item, item_vocab_size + action % action_vocab_size))
    prompt_token_ids.extend(items[history_length : history_length + candidate_length])

    gr_params = {
        "uid": [selected],
        "candidate_num": [candidate_length],
    }
    return prompt_token_ids, gr_params


def build_requests(
    dataset: Path | None,
    *,
    history_length: int,
    candidate_length: int,
    item_vocab_size: int,
    action_vocab_size: int = 32,
    uid: int | None = None,
    uids: list[int] | None = None,
    num_users: int = 0,
    seed: int = 0,
) -> list[tuple[list[int], dict[str, Any]]]:
    """Build one request per user, each carrying that user's own uid.

    A ranking frame scores one user's history, so two users cannot share a
    prompt: the uid has to travel with the tokens it was built from. One
    entry per uid keeps that pairing explicit.
    """
    if num_users:
        if uids or uid is not None:
            raise ValueError("--num-users builds synthetic users; drop --uid and --uids")
        # Synthetic mode ignores the dataset: the users are generated, so
        # --num-users, --seed and --uid define the whole batch and no CSV
        # is read at all.
        return build_synthetic_requests(
            num_users=num_users,
            seed=seed,
            history_length=history_length,
            candidate_length=candidate_length,
            item_vocab_size=item_vocab_size,
            uid_start=0,
            action_vocab_size=action_vocab_size,
        )
    if dataset is None:
        raise ValueError("a dataset path is required unless --num-users is set")
    targets = list(uids) if uids else ([uid] if uid is not None else [None])
    return [
        load_example_request(
            dataset,
            history_length=history_length,
            candidate_length=candidate_length,
            item_vocab_size=item_vocab_size,
            action_vocab_size=action_vocab_size,
            uid=target,
        )
        for target in targets
    ]


def build_inputs(
    requests: list[tuple[list[int], dict[str, Any]]],
    batch_size: int = 1,
):
    """Build one prompt and sampling config per request user.

    ``batch_size`` repeats the whole request list: a bigger batch runs the
    same users again rather than duplicating one user's prompt, so every
    request keeps the uid its tokens were built from.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    prompts = []
    sampling_params = []
    for _ in range(max(1, batch_size)):
        for prompt_token_ids, gr_params in requests:
            request_params = copy.deepcopy(gr_params)
            prompts.append(
                TokensPrompt(
                    prompt_token_ids=list(prompt_token_ids),
                    additional_information=copy.deepcopy(request_params),
                )
            )
            sampling_params.append(
                SamplingParams(
                    temperature=0,
                    max_tokens=1,
                    prompt_logprobs=1,
                    extra_args={"gr_params": request_params},
                )
            )
    return prompts, sampling_params


def _candidate_ranking_values(output: Any, candidate_length: int) -> list[float]:
    prompt_logprobs = output.prompt_logprobs
    if prompt_logprobs is None:
        raise RuntimeError(f"request {output.request_id} returned no ranking values")
    if hasattr(prompt_logprobs, "tolist"):
        values = [float(value) for value in prompt_logprobs.detach().cpu().flatten()]
        # A backend that scores the folded sequence returns one value per
        # position; the candidates occupy the tail of that sequence.
        return values[-candidate_length:] if len(values) > candidate_length else values

    ranking_values = []
    for item in prompt_logprobs:
        if item is None:
            continue
        if isinstance(item, dict):
            value = next(iter(item.values()))
            ranking_values.append(float(value.logprob))
        else:
            ranking_values.append(float(item))
    if len(ranking_values) > candidate_length:
        return ranking_values[-candidate_length:]
    return ranking_values


def _validated_ranking_values(output: Any, candidate_length: int) -> list[float]:
    """Ranking values of one request, rejecting an incomplete result."""
    ranking_values = _candidate_ranking_values(output, candidate_length)
    if len(ranking_values) != candidate_length:
        raise RuntimeError(
            f"{output.request_id}: expected {candidate_length} ranking values, "
            f"got {len(ranking_values)}"
        )
    return ranking_values


def print_results(outputs: list[Any], candidate_length: int, top_k: int) -> None:
    """Print the highest-scoring candidates for every request.

    The ranking head returns a sigmoid score per candidate, so a larger value
    is a better match; the table keeps the top_k best ones, highest first.
    """
    top_k = min(top_k, candidate_length)
    for output in outputs:
        ranking_values = _validated_ranking_values(output, candidate_length)
        ranked = sorted(
            (
                {
                    "item_id": int(token_id),
                    "score": float(ranking_value),
                }
                for token_id, ranking_value in zip(
                    output.prompt_token_ids[-candidate_length:],
                    ranking_values,
                    strict=True,
                )
            ),
            key=lambda candidate: candidate["score"],
            reverse=True,
        )[:top_k]
        print(
            f"request_id={output.request_id} top_{top_k}_of_{candidate_length} (score descending):",
            flush=True,
        )
        for rank, candidate in enumerate(ranked, start=1):
            print(
                f"  rank={rank:>2} item_id={candidate['item_id']:<8} score={candidate['score']:.6f}"
            )
        print(
            json.dumps(
                {
                    "request_id": output.request_id,
                    "top_candidates": ranked,
                }
            )
        )


def _percentile(ordered: list[float], fraction: float) -> float:
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def benchmark_report(
    args: argparse.Namespace,
    *,
    prompt_tokens: int,
    user_ids: list[int],
    requests_per_run: int,
    max_model_len: int,
    latencies_ms: list[float],
    returned_candidates: list[int],
) -> dict[str, Any]:
    ordered = sorted(latencies_ms)
    total_seconds = sum(latencies_ms) / 1000.0
    report: dict[str, Any] = {
        "model_path": str(args.model_path.resolve()),
        "dataset": str(args.dataset.resolve()) if args.dataset else None,
        "num_users": args.num_users,
        "seed": args.seed,
        "device": args.device,
        "user_ids": user_ids,
        "batch_size": args.batch_size,
        "history_length": args.history_length,
        "candidate_length": args.candidate_length,
        "prompt_tokens": prompt_tokens,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "warmup_runs": args.warmup_runs,
        "runs": args.runs,
        "timing_scope": "LLM.generate API call until output objects return; "
        "excludes engine startup, warmup, and result printing",
        "batch_latency_ms": {
            "mean": mean(latencies_ms),
            "p50": _percentile(ordered, 0.50),
            "p95": _percentile(ordered, 0.95),
            "min": ordered[0],
            "max": ordered[-1],
        },
        "total_timed_seconds": total_seconds,
        "requests_per_second": requests_per_run * len(latencies_ms) / total_seconds,
        "candidates_per_second": sum(returned_candidates) / total_seconds,
        "run_details": [
            {
                "run": index + 1,
                "batch_latency_ms": latency,
                "returned_candidates": returned,
            }
            for index, (latency, returned) in enumerate(
                zip(latencies_ms, returned_candidates, strict=True)
            )
        ],
    }
    return report


def engine_kwargs(args: argparse.Namespace, max_model_len: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": str(args.model_path),
        "skip_tokenizer_init": True,
        "enforce_eager": True,
        "async_scheduling": args.async_scheduling,
        "enable_chunked_prefill": False,
        "enable_prefix_caching": False,
        "max_num_seqs": args.batch_size,
        "max_num_batched_tokens": max(
            max_model_len,
            (2 * args.history_length + args.candidate_length) * args.batch_size,
        ),
        "max_model_len": max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "block_size": 128 if args.device == "npu" else 32,
    }
    return kwargs


def main() -> None:
    args = parse_args()
    configure_runtime(args)

    config_path = _config_path(args.model_path)
    item_vocab_size = _item_vocab_size(config_path)
    requests = build_requests(
        args.dataset,
        history_length=args.history_length,
        candidate_length=args.candidate_length,
        item_vocab_size=item_vocab_size,
        action_vocab_size=_action_vocab_size(config_path, item_vocab_size),
        uid=args.uid,
        uids=args.uids,
        num_users=args.num_users,
        seed=args.seed,
    )
    prompt_token_ids = requests[0][0]
    # Record the users the requests were actually built from, not only the flag.
    args.uid = requests[0][1]["uid"][0]
    request_uids = [gr_params["uid"][0] for _, gr_params in requests]
    prompts, sampling_params = build_inputs(requests, args.batch_size)
    requested_len = max(
        max(len(tokens) for tokens, _ in requests) + 1,
        2 * args.history_length + args.candidate_length + 1,
    )
    configured_max_len = (
        args.max_model_len if args.max_model_len is not None else _model_max_len(config_path)
    )
    max_model_len = requested_len if configured_max_len is None else configured_max_len
    if max_model_len < requested_len:
        raise ValueError(
            f"model max length {max_model_len} is smaller than required {requested_len}"
        )

    from vllm import LLM

    print(
        f"device={args.device} uids={request_uids} "
        f"prompt_tokens={len(prompt_token_ids)} candidates={args.candidate_length} "
        f"batch_size={args.batch_size}"
    )
    llm = LLM(**engine_kwargs(args, max_model_len))
    try:
        outputs = []
        timings = []
        returned_candidates: list[int] = []
        for _ in range(args.warmup_runs):
            llm.generate(prompts, sampling_params, use_tqdm=False)
        for run_index in range(1, args.runs + 1):
            started = time.perf_counter()
            outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
            latency_ms = (time.perf_counter() - started) * 1000
            expected_outputs = len(prompts)
            if len(outputs) != expected_outputs:
                raise RuntimeError(f"expected {expected_outputs} outputs, got {len(outputs)}")
            returned = sum(
                len(_validated_ranking_values(output, args.candidate_length)) for output in outputs
            )
            timings.append(latency_ms)
            returned_candidates.append(returned)
            print(
                f"run={run_index}/{args.runs} "
                f"batch_size={args.batch_size} "
                f"history_len={args.history_length} "
                f"candidate_num={args.candidate_length} "
                f"latency_ms={latency_ms:.3f}",
                flush=True,
            )
    finally:
        del llm

    report = benchmark_report(
        args,
        prompt_tokens=len(prompt_token_ids),
        user_ids=request_uids,
        requests_per_run=len(prompts),
        max_model_len=max_model_len,
        latencies_ms=timings,
        returned_candidates=returned_candidates,
    )
    print(json.dumps({"ranking_benchmark": report}, ensure_ascii=False, sort_keys=True))
    if args.output_json is not None:
        output_path = args.output_json.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"benchmark_json={output_path}")
    print_results(outputs, args.candidate_length, args.top_k)


if __name__ == "__main__":
    main()
