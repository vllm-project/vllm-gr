# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Measure Beam completions at fixed arrival rates, including client queue time."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

import aiohttp

from benchmarks.metrics import distribution_ms
from benchmarks.qwen import benchmark_v1
from benchmarks.qwen.make_workload import sample_input_ids


def prompts_for(args: argparse.Namespace) -> list[list[int]]:
    if args.workload_jsonl is None:
        return [
            sample_input_ids(args.seed + i, args.context_len, 1000, 2000)
            for i in range(args.requests)
        ]
    rows = benchmark_v1._load_workload(
        args.workload_jsonl, requests=args.requests, vocab_size=2**31
    )
    if any(len(row["input_ids"]) != args.context_len for row in rows):
        raise ValueError("Every input_ids length must equal --context-len")
    return [row["input_ids"] for row in rows]


def validate_response(body: Any, prompt: list[int], width: int, steps: int) -> None:
    """Check the returned Beam geometry and the identity of the submitted prompt."""
    if not isinstance(body, dict) or body.get("error"):
        raise ValueError("invalid response")
    usage = body.get("usage")
    if (
        not isinstance(usage, dict)
        or usage.get("prompt_tokens") != len(prompt)
        or usage.get("completion_tokens") != width * steps
    ):
        raise ValueError("unexpected token usage")
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != width:
        raise ValueError("unexpected beam count")
    for index, choice in enumerate(choices):
        if (
            not isinstance(choice, dict)
            or choice.get("index") != index
            or choice.get("finish_reason") != "length"
            or choice.get("prompt_token_ids") != prompt
        ):
            raise ValueError("invalid choice or prompt mismatch")
        ids = choice.get("token_ids")
        if (
            not isinstance(ids, list)
            or len(ids) != steps
            or any(type(token) is not int or token < 0 for token in ids)
        ):
            raise ValueError("invalid output token IDs")


def summarize(samples: list[dict[str, Any]], rate: float, elapsed: float) -> dict[str, Any]:
    """Use successful responses for latency and the entire run for throughput."""
    latencies = [s["latency_ms"] for s in samples if not s["error"]]
    count = len(samples)
    errors = count - len(latencies)
    latency = distribution_ms(latencies) if latencies else None
    throughput = len(latencies) / elapsed
    queue = [s["queue_ms"] for s in samples]
    quarter = max(count // 4, 1)
    growth = statistics.median(queue[-quarter:]) - statistics.median(queue[:quarter])
    # This finite-run check screens out undersampled runs and growing backlogs.
    stable = count >= 100 and not errors and throughput >= rate * 0.95 and growth <= 1000 / rate
    return {
        "offered_qps": rate,
        "elapsed_s": elapsed,
        "successful_qps": throughput,
        "successes": len(latencies),
        "errors": errors,
        "error_rate": errors / count,
        "latency_ms": latency,
        "queue_growth_ms": growth,
        "stable": stable,
        "p99_le_55ms": float(latency["p99"]) <= 55 if stable and latency else None,
    }


async def measure(args: argparse.Namespace, prompts: list[list[int]]) -> dict[str, Any]:
    now = asyncio.get_running_loop().time
    url = args.base_url.rstrip("/") + "/v1/completions"

    async def one(prompt: list[int], due: float) -> dict[str, Any]:
        started = now()
        payload = {
            "model": args.model,
            "prompt": prompt,
            "add_special_tokens": False,
            "use_beam_search": True,
            "n": args.beam_width,
            "max_tokens": args.steps,
            "temperature": 0.0,
            "ignore_eos": True,
            "return_token_ids": True,
        }
        error = None
        try:
            async with session.post(url, json=payload, allow_redirects=False) as response:
                data = await response.read()
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}")
                validate_response(json.loads(data), prompt, args.beam_width, args.steps)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            error = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        return {
            "queue_ms": (started - due) * 1000,
            "latency_ms": (now() - due) * 1000,
            "error": error,
        }

    async def sweep(rate: float) -> dict[str, Any]:
        # Each worker takes the next arrival only when free. Scheduled times
        # stay fixed even when every connection is busy and requests queue.
        pending = iter(enumerate(prompts))
        samples: list[dict[str, Any]] = [{} for _ in prompts]

        async def worker() -> None:
            for i, prompt in pending:
                due = start + i / rate
                delay = due - now()
                if delay > 0:
                    await asyncio.sleep(delay)
                samples[i] = await one(prompt, due)

        start = now()
        await asyncio.gather(*(worker() for _ in range(min(len(prompts), args.concurrency))))
        return {**summarize(samples, rate, now() - start), "samples": samples}

    timeout = aiohttp.ClientTimeout(total=args.timeout)
    connector = aiohttp.TCPConnector(limit=args.concurrency)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        first = await one(prompts[0], now())
        warmup = [await one(prompts[i % len(prompts)], now()) for i in range(args.warmup)]
        runs = [await sweep(rate) for rate in args.rates]

    return {
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "client_commit": benchmark_v1._git_commit(Path(__file__).resolve().parents[2]),
        "input_sha256": hashlib.sha256(
            json.dumps(prompts, separators=(",", ":")).encode()
        ).hexdigest(),
        "first_request": first,
        "warmup": warmup,
        "unobserved": ["server_startup_ms", "server_queue_ms", "gpu_stage_ms", "peak_gpu_memory"],
        "runs": runs,
        "best_stable_qps_at_55ms": max(
            (run["successful_qps"] for run in runs if run["p99_le_55ms"]), default=None
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument("--context-len", type=int, choices=(100, 128, 200), default=200)
    parser.add_argument("--workload-jsonl", type=Path, help="Rows with input_ids")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beam-width", required=True, type=int)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--rates", type=float, nargs="+", required=True, help="Offered requests/s")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--requests", type=int, default=100, help="Measured requests per rate")
    parser.add_argument("--timeout", type=float, default=60, help="HTTP timeout in seconds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.beam_width, args.steps, args.concurrency, args.requests) < 1 or args.warmup < 0:
        parser.error("width, steps, concurrency and requests must be positive, warmup nonnegative")
    if any(not math.isfinite(v) or v <= 0 for v in [args.timeout, *args.rates]):
        parser.error("rates and timeout must be finite and positive")
    return args


def main() -> None:
    args = parse_args()
    report = asyncio.run(measure(args, prompts_for(args)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for run in report["runs"]:
        print(json.dumps({k: v for k, v in run.items() if k != "samples"}))
    if any(s["error"] for s in [report["first_request"], *report["warmup"]]) or any(
        run["errors"] for run in report["runs"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
