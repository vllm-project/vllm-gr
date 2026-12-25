# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Load-test a ``vllm serve --gr --grpc`` server with a prepared category's prompts.

A closed loop: each of C callers sends its next ``GenerateBatch`` when the last one returns.
Every batch size first runs once, one request at a time and untimed. That compiles the kernels
its prompt shapes need and gives the beams that the measured passes are compared with.

    python -m benchmarks.minionerec.grpc_load --work W --out-dir O --url grpc://HOST:PORT
"""

import argparse
import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from benchmarks.baseline import write_json
from benchmarks.metrics import distribution_ms
from benchmarks.minionerec.common import utc_now
from benchmarks.minionerec.grpc_engine import GRPCEngine
from benchmarks.minionerec.run import beam_params
from vllm_gr.config.models import SUPPORTED_BEAM_BATCH_SIZES


def measure(engine: GRPCEngine, batches: list, expected: list, callers: int) -> dict[str, Any]:
    """Send every batch once with ``callers`` in flight; a refused request raises."""
    params = beam_params()

    def send(i: int) -> tuple[float, bool]:
        start = time.perf_counter()
        beams = engine.beam_search(batches[i], params, "full")
        return (time.perf_counter() - start) * 1000, beams != expected[i]

    with ThreadPoolExecutor(callers) as pool:
        start = time.perf_counter()
        results = list(pool.map(send, range(len(batches))))
        wall_s = time.perf_counter() - start
    samples = [ms for ms, _ in results]
    return {
        "batch_size": len(batches[0]),
        "concurrency": callers,
        "wall_s": wall_s,
        "rows_per_s": sum(map(len, batches)) / wall_s,
        "latency": distribution_ms(samples),
        "changed_results": sum(changed for _, changed in results),
        "samples_ms": samples,
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True, help="prepare.py output folder")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--url", required=True, help="the server, grpc://HOST:PORT")
    p.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        choices=SUPPORTED_BEAM_BATCH_SIZES,
        help="rows per request; the server's gr.beam_batch_sizes must list each",
    )
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--requests", type=int, default=300, help="for each measurement")
    args = p.parse_args(argv)

    prepared = json.loads((args.work / "prepare.json").read_text(encoding="utf-8"))
    rows = json.loads((args.work / "prompts.json").read_text(encoding="utf-8"))["rows"]
    needed = max(args.batch_sizes) * args.requests
    if needed > len(rows):
        p.error(f"--requests {args.requests} needs {needed} rows, the split has {len(rows)}")
    if min(args.concurrency) < 1 or max(args.concurrency) > args.requests:
        p.error(f"--concurrency must be from 1 to --requests ({args.requests})")
    prompts = [{"prompt_token_ids": row["prompt_ids"]} for row in rows]
    report: dict[str, Any] = {
        "url": args.url,
        "category": prepared["category"],
        "prompts_digest": prepared["digests"]["prompts"],
        "requests": args.requests,
        "started_utc": utc_now(),
        "cells": [],
    }
    print("| Rows per request | Callers | Rows/s | p50 ms | p95 ms | p99 ms | Changed results |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    with GRPCEngine(args.url.removeprefix("grpc://")) as engine:
        for size in args.batch_sizes:
            batches = [prompts[i * size : (i + 1) * size] for i in range(args.requests)]
            expected = [engine.beam_search(batch, beam_params(), "full") for batch in batches]
            for callers in args.concurrency:
                cell = measure(engine, batches, expected, callers)
                report["cells"].append(cell)
                write_json(args.out_dir / "load.json", report)  # keep what a later failure leaves
                p50, p95, p99 = (cell["latency"][q] for q in ("p50", "p95", "p99"))
                print(
                    f"| {size} | {callers} | {cell['rows_per_s']:.1f} "
                    f"| {p50:.1f} | {p95:.1f} | {p99:.1f} | {cell['changed_results']} |",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
