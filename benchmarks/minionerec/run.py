# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run a prepared MiniOneRec category through ``GRLLM.beam_search`` (needs a GPU).

Every engine setting lives here. Each row gets 50 beams of exactly 3 decode steps, ranked
by score; ``predictions.json`` has the shape of MiniOneRec's ``evaluate.py`` output. Beams
follow the Constraint Table unless ``--constraint-mode none`` runs them without it, the
unconstrained baseline that ``native_beam.py`` runs on vLLM's own Beam search. ``--url``
sends the same batches to a ``vllm serve --gr`` started from ``--write-server-config``,
over gRPC when it starts with ``grpc://`` and over HTTP otherwise.

    python -m benchmarks.minionerec.run --work W --out-dir O [--constraint-mode none]
"""

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import yaml

from benchmarks.baseline import write_json
from benchmarks.minionerec.common import (
    BEAM_WIDTH,
    DECODE_STEPS,
    gpu_info,
    row_record,
    run_command,
    utc_now,
)
from benchmarks.minionerec.http_engine import HTTPEngine
from vllm_gr.config.models import SUPPORTED_BEAM_BATCH_SIZES
from vllm_gr.sampling_params import BeamSearchParams

CONSTRAINT_MODES = ("table", "none")
GRAPH_STATS_RPC = "get_gr_beam_graph_runtime_stats"


def batch_sizes_for(rows: int, batch_size: int) -> list[int]:
    return sorted({min(rows, batch_size)} | ({rows % batch_size} - {0}))


def gr_config(
    table: Path,
    digests: Mapping[str, str],
    batch_sizes: Sequence[int],
    *,
    enforce_eager: bool,
    constraint_mode: str = "table",
) -> dict:
    """GR settings; ``constraint_mode="none"`` drops the table and changes nothing else."""
    gr: dict[str, Any] = {
        "beam_graph_enabled": not enforce_eager,
        "beam_batch_sizes": list(batch_sizes),
        "worker_decision": True,
        "beam_width": [BEAM_WIDTH] * DECODE_STEPS,
        "candidate_width": [BEAM_WIDTH] * DECODE_STEPS,
        "max_decode_steps": DECODE_STEPS,
        "constraint_mode": constraint_mode,
    }
    if constraint_mode == "table":
        gr["constraint_table"] = {
            "path": str(table.resolve()),
            "format": "constraint_table_v1",
            "backend": "cuda",
            "max_top_k": BEAM_WIDTH,
            "digests": {"artifact": digests["artifact"], "tokenizer": digests["tokenizer"]},
        }
    return gr


def beam_params() -> BeamSearchParams:
    """Three decode steps, no begin or end sentinel, no length penalty."""
    return BeamSearchParams(
        beam_width=BEAM_WIDTH,
        max_tokens=DECODE_STEPS,
        temperature=0.0,
        ignore_eos=True,
        include_stop_str_in_output=True,
        begin_token=None,
        end_token=None,
        length_penalty=0.0,
    )


def engine_kwargs(
    model_dir: Path,
    gr: dict,
    *,
    batch_size: int,
    longest_prompt: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    enforce_eager: bool,
) -> dict:
    return dict(
        model=str(model_dir),
        gr=gr,
        attention_config={"backend": "CUSTOM"},
        async_scheduling=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=False,
        max_model_len=max_model_len,
        max_num_batched_tokens=max(max_model_len, batch_size * (longest_prompt + 1)),
        max_num_seqs=max(BEAM_WIDTH, batch_size),
        max_logprobs=BEAM_WIDTH,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=enforce_eager,
        seed=0,
    )


def graph_counters(llm: Any) -> list[dict] | str:
    """Each worker's Beam graph counters, or the error text when the engine has none."""
    try:
        return list(llm.collective_rpc(GRAPH_STATS_RPC))
    except Exception as exc:  # evidence only: a finished GPU run must still be written
        return f"{type(exc).__name__}: {exc}"


def _dispatch_counts(stats: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Sum the dispatch counters of all workers, flattening ``gr_prefill_dispatches``."""
    counts: dict[str, int] = {}
    for worker in stats:
        for key, value in worker.items():
            items = value.items() if isinstance(value, Mapping) else [(None, value)]
            for sub, count in items:
                if "dispatches" in key and isinstance(count, int) and not isinstance(count, bool):
                    name = key if sub is None else f"{key}.{sub}"
                    counts[name] = counts.get(name, 0) + count
    return counts


def replay_evidence(
    before: Sequence[Mapping[str, Any]] | str,
    after: Sequence[Mapping[str, Any]] | str,
    *,
    enforce_eager: bool,
) -> dict[str, Any]:
    """Graph label backed by dispatch counters read around the measured batches.

    Replay counts as observed only when a FULL graph dispatch or a Prefill replay counter
    grew; enabling graphs, or capturing them, is not evidence of replay.
    """
    errors = [side for side in (before, after) if isinstance(side, str)]
    deltas: dict[str, int] = {}
    if not errors:
        start, end = _dispatch_counts(before), _dispatch_counts(after)  # type: ignore[arg-type]
        deltas = {k: v - start.get(k, 0) for k, v in end.items() if v != start.get(k, 0)}
    observed = any(
        count > 0 and ("full_dispatches" in key or ".replay:" in key)
        for key, count in deltas.items()
    )
    if enforce_eager:
        label = "eager"
    elif observed:
        label = "graphs, replay observed"
    else:
        label = "graphs enabled, replay not observed"
    evidence: dict[str, Any] = {"label": label, "dispatch_deltas": deltas}
    if errors:
        evidence["error"] = "; ".join(errors)  # type: ignore[arg-type]
    return evidence


def connect(url: str, model: str) -> Any:
    """The client for a running server; ``grpc://HOST:PORT`` needs the ``grpc`` extra."""
    if not url.startswith("grpc://"):
        return HTTPEngine(url, model)
    from benchmarks.minionerec.grpc_engine import GRPCEngine

    return GRPCEngine(url.removeprefix("grpc://"))


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True, help="prepare.py output folder")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8, choices=SUPPORTED_BEAM_BATCH_SIZES)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--max-model-len", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    p.add_argument(
        "--constraint-mode",
        choices=CONSTRAINT_MODES,
        default="table",
        help="none runs Beam search without the Constraint Table (the unconstrained baseline)",
    )
    server = p.add_mutually_exclusive_group()
    server.add_argument(
        "--write-server-config",
        action="store_true",
        help="write the engine settings to OUT_DIR/server.yaml for `vllm serve --gr`, then stop",
    )
    server.add_argument(
        "--url",
        help="run on the server at http://HOST:PORT or grpc://HOST:PORT, not on a local engine",
    )
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be at least 1")
    args.out_dir.mkdir(parents=True, exist_ok=True)  # fail before any GPU time
    started = utc_now()

    work = args.work.resolve()
    prepared = json.loads((work / "prepare.json").read_text(encoding="utf-8"))
    rows = json.loads((work / "prompts.json").read_text(encoding="utf-8"))["rows"][: args.limit]
    prompts = [r["prompt_ids"] for r in rows]
    longest = max(map(len, prompts))
    if longest + DECODE_STEPS > args.max_model_len:
        raise SystemExit(f"longest prompt {longest} does not fit --max-model-len")
    size = args.batch_size
    batches = [list(range(i, min(i + size, len(rows)))) for i in range(0, len(rows), size)]
    catalog = json.loads((work / "catalog" / "catalog.json").read_text(encoding="utf-8"))
    catalog_sids = {"".join(t) for t in catalog}
    gr = gr_config(
        work / "constraint_table.safetensors",
        prepared["digests"],
        batch_sizes_for(len(rows), args.batch_size),
        enforce_eager=args.enforce_eager,
        constraint_mode=args.constraint_mode,
    )
    kw = engine_kwargs(
        work / "model",
        gr,
        batch_size=args.batch_size,
        longest_prompt=longest,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
    )
    if args.write_server_config:
        config = args.out_dir / "server.yaml"
        config.write_text(yaml.safe_dump(kw, sort_keys=False), encoding="utf-8")
        print(f"wrote {config}")
        return 0
    params = beam_params()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm.inputs import tokens_input

    import vllm_gr
    from vllm_gr import GRLLM

    vllm_gr_dir = str(Path(vllm_gr.__file__).resolve().parent)

    tokenizer = AutoTokenizer.from_pretrained(str(work / "model"))
    records: list[dict] = []
    batch_ms: list[float] = []
    t0 = time.perf_counter()
    with connect(args.url, kw["model"]) if args.url else GRLLM(**kw) as llm:
        engine_start_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        llm.beam_search(
            [tokens_input(list(prompts[r]), cache_salt=f"warmup{r}") for r in batches[0]],
            params,
            output_mode="full",
        )
        warmup_s = time.perf_counter() - t1
        counters_before = graph_counters(llm)
        t_loop = time.perf_counter()
        for batch in batches:
            reqs = [tokens_input(list(prompts[r]), cache_salt=f"row{r}") for r in batch]
            tb = time.perf_counter()
            outs = llm.beam_search(reqs, params, output_mode="full")
            batch_ms.append((time.perf_counter() - tb) * 1000)
            for r, out in zip(batch, outs, strict=True):
                records.append(
                    row_record(r, rows[r]["target"], prompts[r], out, tokenizer, catalog_sids)
                )
        loop_wall_s = time.perf_counter() - t_loop
        replay = replay_evidence(
            counters_before, graph_counters(llm), enforce_eager=args.enforce_eager
        )

    if isinstance(llm, HTTPEngine):  # the server returns no scores
        for record in records:
            del record["scores"]
    # json.dumps, not write_json: a non-finite score must not fail after the GPU run.
    (args.out_dir / "predictions.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    write_json(
        args.out_dir / "run_meta.json",
        {
            "runner": "benchmarks.minionerec.run",
            "url": args.url,
            "started_utc": started,
            "finished_utc": utc_now(),
            "category": prepared["category"],
            "rows": len(rows),
            "batch_size": args.batch_size,
            "graph_mode": replay["label"],
            "graph_replay": replay,
            "rows_reordered": sum(r["reordered"] for r in records),
            "versions": {
                "vllm": vllm.__version__,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
            },
            "vllm_gr": {
                "describe": run_command(
                    ["git", "-C", vllm_gr_dir, "describe", "--always", "--dirty", "--abbrev=40"]
                ),
                "version": getattr(vllm_gr, "__version__", None),
            },
            "gpu": None if args.url else gpu_info(),  # the server may be on another host
            "engine_kwargs": {k: v for k, v in kw.items() if k != "gr"},
            "gr": gr,
            "engine_start_s": round(engine_start_s, 2),
            "warmup_s": round(warmup_s, 3),
            "loop_wall_s": round(loop_wall_s, 3),
            "batch_ms": [round(m, 3) for m in batch_ms],
            "out_dir": str(args.out_dir.resolve()),
        },
    )
    print(f"{len(records)} rows in {loop_wall_s:.1f} s; wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
