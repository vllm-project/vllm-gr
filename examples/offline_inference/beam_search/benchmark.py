#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Benchmark offline Beam Search batches without starting a profiler."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

try:
    from . import _beam_common as common
    from . import _beam_runner
except ImportError:
    if __package__:
        raise
    import _beam_common as common  # type: ignore[no-redef]
    import _beam_runner  # type: ignore[no-redef]


def resolve_candidate_widths(args: argparse.Namespace) -> list[int]:
    from vllm_gr.config.beam_widths import (
        request_width_schedules,
        stage_candidate_width,
    )

    steps = args.generated_steps
    configured_widths = (args.beam_width,) * steps
    explicit_width = args.candidate_width if args.candidate_width is not None else args.beam_width
    configured_candidates = (args.beam_width,) + (explicit_width,) * (steps - 1)
    _, per_parent = request_width_schedules(configured_widths, configured_candidates)
    retains_stage_widths = (
        args.constraint_backend == "npu" and configured_candidates == configured_widths
    )
    candidate_width = None if retains_stage_widths else max(configured_candidates)
    output_widths = (
        tuple(args.dynamic_beam_widths)
        if args.dynamic_beam_widths is not None
        else configured_widths
    )
    return [
        stage_candidate_width(output_widths[index], candidate_width, per_parent, index)
        for index in range(steps)
    ]


def benchmark_batches(
    llm: Any, args: argparse.Namespace, prompts: list[Any], params: Any
) -> tuple[list[Any], dict[str, Any]]:
    """Measure repeated cold-Prefill batches and return outputs and a report."""
    if args.repeat is None:
        raise ValueError("benchmark execution requires --repeat")
    if args.repeat <= 0:
        raise ValueError("--repeat must be positive")
    for iteration in range(args.warmup_runs):
        _beam_runner.beam_search(
            llm,
            common.isolate_prompts(prompts, f"warmup-{iteration}"),
            params,
        )
    before = _beam_runner.snapshot_npu_graph_stats(llm, args)

    latencies_ms: list[float] = []
    returned_beams: list[int] = []
    outputs: list[Any] = []
    for iteration in range(args.repeat):
        isolated = common.isolate_prompts(prompts, f"benchmark-{iteration}")
        started = perf_counter()
        outputs = _beam_runner.beam_search(llm, isolated, params)
        latencies_ms.append((perf_counter() - started) * 1000.0)
        if len(outputs) != len(prompts):
            raise RuntimeError(f"expected {len(prompts)} request outputs, got {len(outputs)}")
        # Count candidates outside timing; do not tokenize/decode or print here.
        returned_beams.append(sum(len(output.sequences) for output in outputs))

    ordered = sorted(latencies_ms)
    total_seconds = sum(latencies_ms) / 1000.0
    if total_seconds <= 0.0:
        raise RuntimeError("collected latencies sum to zero; cannot compute throughput")
    candidate_widths = resolve_candidate_widths(args)
    report: dict[str, Any] = {
        "model": str(args.model.resolve()),
        "catalog": str(args.catalog.resolve()) if args.catalog is not None else None,
        "prompt": str(args.prompt.resolve()) if args.prompt is not None else None,
        "constraint_backend": args.constraint_backend,
        "execution": "eager" if args.enforce_eager else "graph",
        "batch_size": args.batch_size,
        "beam_width": args.beam_width,
        "candidate_width": args.candidate_width,
        "candidate_widths": candidate_widths,
        "prefill_graph_enabled": not (
            args.enforce_eager or getattr(args, "no_prefill_graph", False)
        ),
        "input_len": args.input_len,
        "generated_steps": args.generated_steps,
        "length_penalty": args.length_penalty,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "warmup_runs": args.warmup_runs,
        "repeat": args.repeat,
        "prefix_caching": "enabled; isolated salt per row and run (cold Prefill)",
        "timing_scope": "beam_search API call until output objects return; excludes engine startup, "
        "warmup, pre-call prompt preparation and post-call result inspection/printing",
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
    _beam_runner.finish_npu_graph_benchmark(llm, args, before, runs=args.repeat, benchmark=report)
    return outputs, report


def _run_benchmark(args: argparse.Namespace, artifact_path: Path | None) -> None:
    prompt_token_ids = _beam_runner.prepare_prompt_token_ids(args)
    capacity = _beam_runner.beam_prefill_capacity(args, len(prompt_token_ids))
    tokenizer, result = _beam_runner.run_engine(
        args,
        artifact_path,
        prompt_token_ids,
        capacity,
        lambda llm, prompts, params: benchmark_batches(llm, args, prompts, params),
    )
    outputs, report = result
    print(json.dumps({"beam_benchmark": report}, ensure_ascii=False, sort_keys=True))
    if args.output_json is not None:
        output_path = args.output_json.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"benchmark_json={output_path}")
    _beam_runner.print_beam_outputs(outputs, args, tokenizer)


def main() -> None:
    args = common.prepare_args(mode="benchmark", description=__doc__)
    if args.catalog is None:
        _run_benchmark(args, None)
        return
    with tempfile.TemporaryDirectory(prefix="vllm-gr-beam-v1-") as directory:
        artifact_path = Path(directory).resolve() / "constraint_table.safetensors"
        _run_benchmark(args, artifact_path)


if __name__ == "__main__":
    main()
