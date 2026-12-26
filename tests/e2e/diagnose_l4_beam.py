# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Monitor the L4 gate and run a separate, non-gating Beam stage trace afterwards."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

from benchmarks.beam_search import measure_latency as driver

# All cases share one engine. Only the reverse sweep starts after an idle period.
PLAN = (
    [("forward", b) for b in (1, 2, 4)]
    + [(f"continuous-{i}", 4) for i in range(1, 6)]
    + [("after-idle", b) for b in (4, 2, 1)]
)
IDLE_SECONDS = 60


@contextmanager
def monitor(output: Path) -> Iterator[None]:
    """One long-lived sampler covers both pytest and the separate diagnostic."""
    sampler = None
    try:
        output.mkdir(parents=True, exist_ok=True)
        fields = (
            "timestamp,uuid,pci.bus_id,clocks.current.sm,clocks.current.memory,"
            "power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used"
        )
        help_text = subprocess.run(
            ["nvidia-smi", "--help-query-gpu"], capture_output=True, text=True, timeout=5
        ).stdout
        for reason in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
            if reason in help_text:
                fields += "," + reason
                break
        with (output / "gpu.csv").open("w") as stream:
            sampler = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,nounits", "-l", "1"],
                env={**os.environ, "TZ": "UTC"},
                stdout=stream,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"L4 GPU monitor unavailable: {exc}")
    try:
        yield
    finally:
        if sampler is not None:
            if sampler.poll() is None:
                sampler.terminate()
                try:
                    sampler.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    sampler.kill()
                    sampler.wait()
            else:
                print(f"L4 GPU monitor exited early: {sampler.returncode}")


def run_gate(command: list[str], root: Path) -> int:
    started = time.monotonic()
    with monitor(root / "diagnostics"):
        status = subprocess.run(command).returncode
        # A latency failure still leaves a usable workload. Reserve cleanup time
        # under the job's 180-minute timeout and never replace the gate verdict.
        if (
            status in (0, 1)
            and (root / "setup.json").is_file()
            and time.monotonic() - started < 150 * 60
        ):
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", "tests.e2e.diagnose_l4_beam", "--trace"],
                    timeout=15 * 60,
                    check=True,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"L4 stage trace incomplete: {exc}")
        else:
            print("L4 stage trace skipped (gate interrupted, missing setup or time budget)")
    return status if status >= 0 else 128 - status


def counters() -> dict[str, float]:
    """Read cumulative counters outside the timed call. Missing counters stay absent."""
    result = {"process_cpu_ms": time.process_time_ns() / 1e6}
    try:
        fields = Path("/proc/thread-self/schedstat").read_text().split()
        result["caller_runqueue_ms"] = int(fields[1]) / 1e6
    except (OSError, ValueError, IndexError):
        pass
    try:
        line = Path("/sys/fs/cgroup/cpu.pressure").read_text().splitlines()[0]
        result["cpu_pressure_some_ms"] = int(line.split("total=")[1]) / 1000
    except (OSError, ValueError, IndexError):
        pass
    return result


def worker_state(worker: Any) -> dict[str, Any]:
    from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats

    runner = worker.model_runner
    sessions = getattr(runner, "_beam_sessions", None)
    return {
        "active_sessions": len(sessions) if sessions is not None else None,
        "graphs": get_beam_graph_runtime_stats(worker),
    }


def snapshot(llm: Any) -> dict[str, Any]:
    """Check retention at round boundaries, outside all timed intervals."""
    state: dict[str, Any] = {}
    try:
        state["workers"] = llm.collective_rpc(worker_state)
        scheduler = llm.llm_engine.engine_core.engine_core.scheduler
        state["free_kv_blocks"] = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        state["rss_bytes"] = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf(
            "SC_PAGE_SIZE"
        )
    except (AttributeError, OSError, RuntimeError, ValueError, IndexError) as exc:
        state["unavailable"] = str(exc)
    return state


def trace_batch(
    llm: Any, ids: list[list[int]], params: Any, tokenizer: Any, width: int
) -> dict[str, Any]:
    import torch

    from tests.e2e.run_offline_benchmark_gpu import measure_request_diagnostic

    row: dict[str, Any] = {}
    candidates: list[list[tuple[list[int], float]]] = []

    def call(prompts: list[Any], sampling: Any) -> list[Any]:
        before = counters()
        row["start_unix_ns"] = time.time_ns()
        start = time.perf_counter_ns()
        outputs: list[Any] = llm.beam_search(
            prompts, sampling, use_tqdm=False, output_mode="compact"
        )
        searched = time.perf_counter_ns()
        for output in outputs:
            candidates.append(
                [(list(s.token_ids), float(s.cumulative_logprob)) for s in output.sequences]
            )
        materialized = time.perf_counter_ns()
        texts = [
            tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            for group in candidates
            for tokens, _ in group
        ]
        decoded = time.perf_counter_ns()
        torch.accelerator.synchronize()
        end = time.perf_counter_ns()
        after = counters()
        row.update({key: after[key] - before[key] for key in after.keys() & before.keys()})
        row.update(
            total_ms=(end - start) / 1e6,
            search_host_ms=(searched - start) / 1e6,
            materialize_ms=(materialized - searched) / 1e6,
            detokenize_ms=(decoded - materialized) / 1e6,
            sync_ms=(end - decoded) / 1e6,
        )
        for output, expected in zip(outputs, ids, strict=True):
            if tuple(output.prompt_token_ids) != tuple(expected):
                raise RuntimeError("Diagnostic output prompt/order mismatch")
        for text in texts:
            driver.validate_sid_text(text, "L4 trace")
        return outputs

    # "v1" selects the persistent Beam API. The CUDA model runner is V2.
    stages = measure_request_diagnostic(llm, ids, params, "v1", call)
    for key in (
        "prefill_ms",
        "decode_ms",
        "prefill_gpu_compute_ms",
        "decode_gpu_compute_ms",
        "prefill_dispatch_ms",
        "prefill_device_idle_ms",
        "decode_device_idle_ms",
    ):
        row[key] = stages[key]
    for group in candidates:
        if len(group) != width:
            raise RuntimeError("Incomplete Beam output")
        for tokens, score in group:
            if not math.isfinite(score):
                raise RuntimeError("Non-finite Beam score")
            driver.validate_sid_tokens(tokenizer, tokens, "L4 trace")
    row["allocated_bytes"] = torch.accelerator.memory_allocated()
    row["reserved_bytes"] = torch.accelerator.memory_reserved()
    return row


def trace(root: Path) -> None:
    from tests.e2e.run_offline_benchmark_gpu import verify_model_runner

    output = root / "diagnostics"
    setup = json.loads((root / "setup.json").read_text())
    driver.write_json(output / "setup.json", setup)
    args = argparse.Namespace(
        **{
            **setup,
            "output_dir": output,
            "input_len": setup["input_tokens_including_sid_begin"],
            "batch_sizes": [b for _, b in PLAN],
        }
    )
    path = output / "stages.json"
    report: dict[str, Any] = {
        "complete": False,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "idle_seconds": IDLE_SECONDS,
        "settings": {
            k: setup[k]
            for k in (
                "model",
                "revision",
                "beam_width",
                "generated_steps",
                "input_tokens_including_sid_begin",
                "warmup_runs",
                "measured_runs",
                "artifact_digest",
                "tokenizer_digest",
                "benchmark_driver_sha256",
            )
        },
        "rounds": [],
    }
    driver.write_json(path, report)
    canonical = driver._measure_offline_batch
    index = 0

    def measure(
        llm: Any,
        prompts: Any,
        params: Any,
        tokenizer: Any,
        ids: list[list[int]],
        count: int,
        width: int,
    ) -> float:
        nonlocal index
        number, iteration = divmod(index, args.warmup_runs + args.measured_runs)
        index += 1
        label, expected = PLAN[number]
        if count != expected:
            raise RuntimeError("Unexpected diagnostic batch order")
        if index == 1:
            report["runner"] = verify_model_runner(llm, "v2")
            if (root / "prompt_token_ids.json").read_bytes() != (
                output / "prompt_token_ids.json"
            ).read_bytes():
                raise RuntimeError("Diagnostic prompt IDs differ from the gate")
        if iteration == 0:
            if label == "after-idle" and count == 4:
                time.sleep(IDLE_SECONDS)
            report["rounds"].append({"label": label, "batch": count, "samples": []})
        if iteration < args.warmup_runs:
            return float(canonical(llm, prompts, params, tokenizer, ids, count, width))
        current = report["rounds"][-1]
        samples = current["samples"]
        if not samples:
            current["before"] = snapshot(llm)
        sample = trace_batch(llm, ids[:count], params, tokenizer, width)
        samples.append(sample)
        if len(samples) == args.measured_runs:
            current["after"] = snapshot(llm)
            current["means"] = {
                k: statistics.fmean(s[k] for s in samples)
                for k in sample
                if k.endswith("_ms") and all(k in s for s in samples)
            }
            driver.write_json(path, report)
            print(f"L4_TRACE {label} B={count} {json.dumps(current['means'])}", flush=True)
        return float(sample["total_ms"])

    # Reuse the gate's exact engine settings, padding, warmups and pinned inputs.
    result: dict[str, Any] = {"cases": []}
    with patch.object(driver, "_measure_offline_batch", measure):
        driver.run_offline(args, Path(setup["prompt"]).read_text(encoding="utf-8").strip(), result)
    if len(result["cases"]) != len(PLAN) or index != len(PLAN) * (
        args.warmup_runs + args.measured_runs
    ):
        raise RuntimeError("Incomplete L4 trace")
    report.update(complete=True, vllm_version=result["vllm_version"])
    driver.write_json(path, report)


if __name__ == "__main__":
    root = Path(os.environ["V1_PERF_OUTPUT_DIR"]).resolve()
    if sys.argv[1:] == ["--trace"]:
        os.environ.pop("VLLM_USE_V2_MODEL_RUNNER", None)
        os.environ.update(
            VLLM_ENABLE_V1_MULTIPROCESSING="0",
            VLLM_GR_TARGET_DEVICE="cuda",
            V1_PERF_REPO_ROOT=str(Path.cwd()),
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
        )
        trace(root)
    else:
        sys.exit(run_gate(sys.argv[1:], root))
