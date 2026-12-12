#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run CoT-to-SID Beam Search from the offline Beam Search example."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

import regex as re

try:
    from . import _beam_common as common
    from . import _beam_runner
    from .thinking import make_thinking_prompt, single_thinking_token
except ImportError:
    if __package__:
        raise
    import _beam_common as common  # type: ignore[no-redef]
    import _beam_runner  # type: ignore[no-redef]
    from thinking import (  # type: ignore[no-redef]
        make_thinking_prompt,
        single_thinking_token,
    )


def make_cot_prompt(tokenizer: Any, path: Path) -> list[int]:
    """Preserve the full input; reopen only the terminal empty thinking span."""
    single_thinking_token(tokenizer, "<think>")
    single_thinking_token(tokenizer, "</think>")
    ids = make_thinking_prompt(tokenizer, path)
    # Some OneRec templates accept enable_thinking but leave the tag to the model.
    rendered = tokenizer.decode(ids, skip_special_tokens=False)
    if re.search(r"</think>\s*$", rendered):
        raise ValueError("CoT cannot replace a nonempty thinking span from the chat template")
    if not re.search(r"<think>\s*$", rendered):
        ids.extend(tokenizer.encode("<think>\n", add_special_tokens=False))
    if not ids:
        raise ValueError("CoT prompt is empty")
    return ids


def execute_cot_beam_batch(
    llm: Any, args: argparse.Namespace, prompts: list[Any], params: Any
) -> tuple[list[Any], dict[str, Any]]:
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    close_id = single_thinking_token(tokenizer, "</think>")
    started = perf_counter()
    completions = llm.generate(
        prompts,
        SamplingParams(
            max_tokens=args.cot_max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
            stop_token_ids=[close_id],
            detokenize=False,
        ),
        use_tqdm=False,
    )
    thinking_ms = (perf_counter() - started) * 1000.0
    if len(completions) != len(prompts):
        raise RuntimeError("CoT returned a different request count; Beam was not started")
    separator = list(tokenizer.encode("\n\n", add_special_tokens=False))
    beam_prompts = []
    records = []
    for index, (prompt, result) in enumerate(zip(prompts, completions, strict=True)):
        # LLM.generate returns results in input order. Verify their source IDs
        # before associating each continuation with its SID request.
        if result.prompt_token_ids != prompt["prompt_token_ids"]:
            raise RuntimeError(f"request {index}: CoT prompt/order mismatch; Beam was not started")
        if len(result.outputs) != 1:
            raise RuntimeError("CoT requires one continuation per request")
        completion = result.outputs[0]
        ids = list(completion.token_ids)
        forced_close = False
        if (
            ids
            and ids[-1] != close_id
            and completion.finish_reason == "length"
            and len(ids) == args.cot_max_tokens
            and getattr(args, "cot_on_limit", "error") == "truncate"
        ):
            ids.append(close_id)
            forced_close = True
        if not ids or ids[-1] != close_id:
            raise RuntimeError(
                f"request {index}: CoT did not reach </think> "
                f"(finish_reason={completion.finish_reason}); increase --cot-max-tokens "
                "or check the model/prompt. Beam was not started."
            )
        combined = [*prompt["prompt_token_ids"], *ids, *separator]
        if len(combined) + args.generated_steps + 2 > args.max_model_len:
            raise ValueError("CoT plus SID generation exceeds --max-model-len")
        # Keep the initial token-handoff feature independent of partial-prefix
        # reuse between ordinary Decode and the GR Beam runtime.
        beam_prompts.append(
            dict(
                prompt,
                prompt_token_ids=combined,
                cache_salt=f"{prompt.get('cache_salt', 'offline-cot')}-sid-row-{index}",
            )
        )
        records.append(
            {
                "request": index,
                "thinking_token_ids": ids,
                "generated_thinking_token_ids": list(completion.token_ids),
                "thinking_text": tokenizer.decode(ids, skip_special_tokens=False),
                "thinking_tokens": len(ids),
                "generated_thinking_tokens": len(completion.token_ids),
                "thinking_truncated": forced_close,
                "forced_close": forced_close,
                "beam_prompt_tokens": len(combined),
            }
        )
    started = perf_counter()
    outputs: list[Any] = llm.beam_search(beam_prompts, params, output_mode="full")
    if len(outputs) != len(prompts):
        raise RuntimeError("Beam returned a different request count after CoT")
    report = {
        "thinking_ms": thinking_ms,
        "beam_ms": (perf_counter() - started) * 1000.0,
        "requests": records,
        "kv_handoff": "token IDs only; separate cache salts for thinking and SID Prefill",
    }
    return outputs, report


def _benchmark_cot(
    llm: Any, args: argparse.Namespace, prompts: list[Any], params: Any
) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    for iteration in range(args.warmup_runs):
        execute_cot_beam_batch(
            llm,
            args,
            common.isolate_prompts(prompts, f"cot-warmup-{iteration}"),
            params,
        )
    latencies_ms: list[float] = []
    returned_beams: list[int] = []
    outputs: list[Any] = []
    cot_report: dict[str, Any] | None = None
    for iteration in range(args.repeat):
        isolated = common.isolate_prompts(prompts, f"cot-benchmark-{iteration}")
        started = perf_counter()
        outputs, cot_report = execute_cot_beam_batch(llm, args, isolated, params)
        latencies_ms.append((perf_counter() - started) * 1000.0)
        if len(outputs) != len(prompts):
            raise RuntimeError(f"expected {len(prompts)} request outputs, got {len(outputs)}")
        returned_beams.append(sum(len(output.sequences) for output in outputs))
    if cot_report is None:
        raise RuntimeError("CoT benchmark did not return a report")
    ordered = sorted(latencies_ms)
    total_seconds = sum(latencies_ms) / 1000.0
    if total_seconds <= 0.0:
        raise RuntimeError("collected latencies sum to zero; cannot compute throughput")
    report: dict[str, Any] = {
        "model": str(args.model.resolve()),
        "catalog": str(args.catalog.resolve()),
        "prompt": str(args.prompt.resolve()),
        "constraint_backend": args.constraint_backend,
        "execution": "eager" if args.enforce_eager else "graph",
        "batch_size": args.batch_size,
        "beam_width": args.beam_width,
        "input_len": None,
        "generated_steps": args.generated_steps,
        "length_penalty": args.length_penalty,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "warmup_runs": args.warmup_runs,
        "repeat": args.repeat,
        "mode": "cot_beam",
        "cot_input_tokens": len(prompts[0]["prompt_token_ids"]),
        "cot_max_tokens": args.cot_max_tokens,
        "cot_on_limit": args.cot_on_limit,
        "prefix_caching": "enabled; isolated salt per row and run (cold Prefill)",
        "timing_scope": "CoT generation, token handoff and beam_search until outputs return; "
        "excludes startup, warmup and printing",
        "batch_latency_ms": {
            "mean": mean(latencies_ms),
            "p50": common.percentile(ordered, 0.50),
            "p95": common.percentile(ordered, 0.95),
            "min": ordered[0],
            "max": ordered[-1],
        },
        "total_timed_seconds": total_seconds,
        "requests_per_second": len(prompts) * len(latencies_ms) / total_seconds,
        "returned_beams_per_second": sum(returned_beams) / total_seconds,
        "runs": [
            {"run": index + 1, "batch_latency_ms": latency, "returned_beams": beams}
            for index, (latency, beams) in enumerate(zip(latencies_ms, returned_beams, strict=True))
        ],
    }
    if args.dynamic_beam_widths is not None:
        report["dynamic_beam_widths"] = list(args.dynamic_beam_widths)
    if args.result_width is not None:
        report["result_width"] = args.result_width
    return outputs, report, cot_report


def _execute_cot(
    llm: Any, args: argparse.Namespace, prompts: list[Any], params: Any
) -> tuple[list[Any], dict[str, Any] | None, dict[str, Any]]:
    if args.repeat is not None:
        outputs, benchmark, cot_report = _benchmark_cot(llm, args, prompts, params)
        _beam_runner.print_npu_graph_stats(llm, args, benchmark)
        return outputs, benchmark, cot_report
    if args.profile_dir is None:
        outputs, cot_report = execute_cot_beam_batch(llm, args, prompts, params)
        _beam_runner.print_npu_graph_stats(llm, args)
        return outputs, None, cot_report

    for iteration in range(args.profile_warmup_runs):
        execute_cot_beam_batch(
            llm,
            args,
            common.isolate_prompts(prompts, f"cot-profile-warmup-{iteration}"),
            params,
        )
    outputs: list[Any] = []
    cot_report: dict[str, Any] = {}
    llm.start_profile(
        f"offline_cot_{'eager' if args.enforce_eager else 'graph'}_b{args.batch_size}"
    )
    try:
        for iteration in range(args.profile_runs):
            outputs, cot_report = execute_cot_beam_batch(
                llm,
                args,
                common.isolate_prompts(prompts, f"cot-profile-{iteration}"),
                params,
            )
    finally:
        llm.stop_profile()
    _beam_runner.print_npu_graph_stats(llm, args)
    return outputs, None, cot_report


def run_cot(args: argparse.Namespace) -> None:
    """Build the engine and run CoT-to-SID Beam Search."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model.resolve()), trust_remote_code=True)
    prompt_token_ids = make_cot_prompt(tokenizer, args.prompt.resolve())
    separator_len = len(tokenizer.encode("\n\n", add_special_tokens=False))
    forced_close_reserve = int(args.cot_on_limit == "truncate")
    longest_prompt = (
        len(prompt_token_ids) + args.cot_max_tokens + forced_close_reserve + separator_len + 1
    )
    if longest_prompt + args.generated_steps + 1 > args.max_model_len:
        raise ValueError("full prompt plus --cot-max-tokens and SID budget exceeds --max-model-len")
    print(f"mode=cot_beam input_tokens={len(prompt_token_ids)}; --input-len is not used")
    with tempfile.TemporaryDirectory(prefix="vllm-gr-beam-v1-") as directory:
        artifact_path = Path(directory).resolve() / "constraint_table.safetensors"
        result_tokenizer, result = _beam_runner.run_engine(
            args,
            artifact_path,
            prompt_token_ids,
            args.batch_size * longest_prompt,
            lambda llm, prompts, params: _execute_cot(llm, args, prompts, params),
        )
        outputs, benchmark, cot_report = result
        print(json.dumps({"cot_beam": cot_report}, ensure_ascii=False))
        if any(row["thinking_truncated"] for row in cot_report["requests"]):
            print(
                "CoT budget exhausted: explicitly truncated (--cot-on-limit=truncate); "
                "this is not a naturally completed thinking span"
            )
        if benchmark is not None:
            print(json.dumps({"beam_benchmark": benchmark}, ensure_ascii=False, sort_keys=True))
        _beam_runner.print_beam_outputs(outputs, args, result_tokenizer)
        if args.output_json is not None:
            report = {
                "mode": "cot_beam",
                "cot": cot_report,
                "benchmark": benchmark,
                "results": [
                    [
                        {"tokens": list(seq.tokens), "cumulative_logprob": float(seq.cum_logprob)}
                        for seq in output.sequences
                    ]
                    for output in outputs
                ],
            }
            path = args.output_json.resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"cot_json={path}")


def main() -> None:
    args = common.prepare_args(mode="cot", description=__doc__)
    run_cot(args)


if __name__ == "__main__":
    main()
