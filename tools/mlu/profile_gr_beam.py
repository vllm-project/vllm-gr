# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Measure fixed Qwen3 or OneRec MLU Beam workloads and profile device stages."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from collections import defaultdict
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from probe_gr_beam import (
    WIDTH,
    ProbeProfile,
    beam_profile,
    engine_options,
    fixture,
    fixture_prompts,
)
from transformers import AutoTokenizer

import vllm_gr
from vllm_gr.constraints.versioned_table import current_backend
from vllm_gr.entrypoints.gr import GRLLM
from vllm_gr.sampling_params import BeamSearchParams


class PerformanceProbeExtension:
    def start_runtime_trace(self) -> None:
        self._gr_runtime_trace = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.MLU],
            record_shapes=True,
        )
        self._gr_runtime_trace.start()

    def stop_runtime_trace(self, path: str) -> None:
        trace = self._gr_runtime_trace
        try:
            trace.stop()
            trace.export_chrome_trace(path)
        finally:
            del self._gr_runtime_trace

    def start_measurement(self, instrument_device: bool) -> None:
        runner = getattr(self, "worker", self).model_runner
        device = runner.device
        torch.mlu.reset_peak_memory_stats(device)
        if runner._gr_prefill_graph is not None:
            runner._gr_prefill_graph.start_replay_measurement()
        self._gr_profile = {
            "prefill_tokens": [],
            "events": defaultdict(list),
            "stage": -1,
            "initial_graphs": runner.gr_graph_status(),
        }

        def wrap(target, name, label):
            original = getattr(target, name)

            def record(*args, **kwargs):
                stage = label()
                start = torch.mlu.Event(enable_timing=True)
                end = torch.mlu.Event(enable_timing=True)
                start.record()
                with torch.profiler.record_function(f"gr.mlu.{stage}"):
                    result = original(*args, **kwargs)
                end.record()
                self._gr_profile["events"][stage].append((start, end))
                return result

            setattr(target, name, record)

        if instrument_device:
            execute = runner.execute_gr_stage

            def track_stage(scheduled, *args, **kwargs):
                owner = runner._gr_owner
                self._gr_profile["stage"] = 0 if owner is None else owner.last_stage.stage_index + 1
                return execute(scheduled, *args, **kwargs)

            runner.execute_gr_stage = track_stage
            wrap(runner, "_prefill_logits", lambda: "prefill_and_head")
            wrap(runner, "_decode_logits", lambda: f"decode{self._gr_profile['stage']}_and_head")
            wrap(
                runner.model, "compute_logits", lambda: f"lm_head_stage{self._gr_profile['stage']}"
            )
            wrap(runner, "sample_gr_stage", lambda: f"sample_stage{self._gr_profile['stage']}")
            wrap(current_backend(runner.constraint_backend), "select", lambda: "constraint_select")
            pool = runner._gr_attention_execution
            if hasattr(pool, "prepare_prompt"):
                wrap(pool, "prepare_prompt", lambda: "paged_prompt_copy")
            wrap(pool, "reorder", lambda: "kv_reorder")
            wrap(runner, "retire_gr_stage", lambda: "retirement")

        prefill = runner._prefill_logits

        def count_prefill(owner, scheduled, *args, **kwargs):
            self._gr_profile["prefill_tokens"].append(scheduled.total_num_scheduled_tokens)
            return prefill(owner, scheduled, *args, **kwargs)

        runner._prefill_logits = count_prefill

    def read_measurement(self):
        runner = getattr(self, "worker", self).model_runner
        device = runner.device
        torch.mlu.synchronize(device)
        graphs = _graph_deltas(self._gr_profile["initial_graphs"], runner.gr_graph_status())
        if runner._gr_prefill_graph is not None:
            graphs["prefill"]["replayed"] = runner._gr_prefill_graph.finish_replay_measurement()
        return {
            "prefill_tokens": self._gr_profile["prefill_tokens"],
            "device_stage_ms": {
                label: [start.elapsed_time(end) for start, end in events]
                for label, events in self._gr_profile["events"].items()
            },
            "peak_allocated_bytes": torch.mlu.max_memory_allocated(device),
            "peak_reserved_bytes": torch.mlu.max_memory_reserved(device),
            "private_kv_bytes": runner._gr_attention_execution.device_bytes,
            "kv_pool_type": type(runner._gr_attention_execution).__name__,
            "catalog_bytes": current_backend(runner.constraint_backend).info.device_memory_bytes,
            "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "graphs": graphs,
        }


def _graph_deltas(before, after):
    """Keep the final graph inventory and count activity during measurement."""
    measured = dict(after)
    for name in ("captures", "replays", "evictions"):
        if name in after:
            measured[name] = after[name] - before.get(name, 0)
    for name in ("replayed", "fallback"):
        if name in after:
            initial = before.get(name, {})
            measured[name] = {
                key: count - initial.get(key, 0)
                for key, count in after[name].items()
                if count > initial.get(key, 0)
            }
    if "prefill" in after:
        measured["prefill"] = _graph_deltas(before.get("prefill", {}), after["prefill"])
    return measured


def _quantiles(ms):
    return {
        name: float(np.percentile(ms, p)) for name, p in (("p50", 50), ("p95", 95), ("p99", 99))
    }


def run(model, work, *, iterations, cache, instrument_device, profile, trace_output=None):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    legal, artifact, artifact_digest, tokenizer_digest = fixture(tokenizer, model, work, profile)
    _, prompt = fixture_prompts(tokenizer, profile)
    boundaries = profile.boundary_tokens
    if boundaries:
        begin, end = tokenizer.convert_tokens_to_ids(
            [boundaries["begin_token"], boundaries["end_token"]]
        )
        legal = {(begin, *path, end) for path in legal}
    options = engine_options(model)
    options["attention_config"] = {"backend": "CUSTOM"}
    options["worker_extension_cls"] = f"{Path(__file__).stem}.PerformanceProbeExtension"
    gr = beam_profile(
        artifact,
        artifact_digest,
        tokenizer_digest,
        decode_graph=profile.decode_graph,
        prefill_graph=profile.prefill_graph,
        paged_decode=profile.paged_decode,
    )
    params = BeamSearchParams(
        beam_width=WIDTH,
        max_tokens=3 + len(boundaries),
        temperature=0,
        ignore_eos=True,
        **boundaries,
    )
    expected = None
    samples = []

    def search(i):
        salt = "gr-mlu-profile-hot" if cache == "warm" else f"gr-mlu-profile-cold-{i}"
        (result,) = engine.beam_search(
            [{"prompt_token_ids": prompt, "cache_salt": salt}], params, output_mode="compact"
        )
        sequences = [seq.token_ids for seq in result.sequences]
        if len(sequences) != WIDTH or set(sequences) != legal:
            raise RuntimeError(f"Beam request {i} returned unexpected sequences {sequences}")
        if any(seq.finish_reason != "length" for seq in result.sequences):
            raise RuntimeError(f"Beam request {i} did not finish all sequences by length")
        return sequences

    startup = time.perf_counter()
    with GRLLM(**options, gr=gr) as engine:
        startup_ms = (time.perf_counter() - startup) * 1000
        for i in range(-3, 0):
            expected = search(i)
        engine.collective_rpc("start_measurement", args=(instrument_device,))
        for i in range(iterations):
            started = time.perf_counter_ns()
            sequences = search(i)
            samples.append((time.perf_counter_ns() - started) / 1_000_000)
            if sequences != expected:
                raise RuntimeError(f"Measured Beam request {i} changed the warmup ranking")
        (worker,) = engine.collective_rpc("read_measurement")
        if trace_output is not None:
            engine.collective_rpc("start_runtime_trace")
            try:
                traced_sequences = search(iterations)
                if traced_sequences != expected:
                    raise RuntimeError("Traced Beam request changed the warmup ranking")
            finally:
                engine.collective_rpc("stop_runtime_trace", args=(str(trace_output),))
    scheduled = 1 if cache == "warm" else len(prompt) + int("begin_token" in boundaries)
    if worker["prefill_tokens"] != [scheduled] * iterations:
        raise RuntimeError(f"Unexpected Prefill token counts {worker['prefill_tokens']}")
    return {
        "status": "passed",
        "versions": {
            name: metadata.version(name) for name in ("vllm-gr", "vllm", "vllm-mlu", "torch-mlu")
        },
        "package": vllm_gr.__file__,
        "model_config_sha256": hashlib.sha256((model / "config.json").read_bytes()).hexdigest(),
        "tokenizer_digest": tokenizer_digest,
        "catalog_digest": artifact_digest,
        "prompt_token_ids": prompt,
        "sequences": expected,
        "cache": cache,
        "width": WIDTH,
        "profile": profile.name,
        "paged_decode": profile.paged_decode,
        "instrument_device": instrument_device,
        "decode_graph": profile.decode_graph,
        "prefill_graph": profile.prefill_graph,
        "startup_ms": startup_ms,
        "request_ms": samples,
        "quantiles_ms": _quantiles(samples),
        "requests_per_second": len(samples) * 1000 / sum(samples),
        "runtime_trace": str(trace_output) if trace_output is not None else None,
        **worker,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--profile", choices=("qwen3", "onerec"), default="qwen3")
    parser.add_argument("--cache", required=True, choices=("cold", "warm"))
    parser.add_argument("--iterations", required=True, type=int)
    parser.add_argument("--instrument-device", action="store_true")
    parser.add_argument(
        "--trace-output",
        type=Path,
        help="Write a CPU/MLU Chrome trace of one request outside the measured iterations",
    )
    parser.add_argument("--decode-graph", action="store_true")
    parser.add_argument("--prefill-graph", action="store_true")
    parser.add_argument("--paged-decode", action="store_true")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.prefill_graph and not args.decode_graph:
        parser.error("--prefill-graph requires --decode-graph")
    if args.trace_output is not None:
        args.trace_output = args.trace_output.resolve()
        args.trace_output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mlu-beam-profile-") as directory:
        report = run(
            args.model,
            Path(directory),
            iterations=args.iterations,
            cache=args.cache,
            instrument_device=args.instrument_device,
            trace_output=args.trace_output,
            profile=ProbeProfile(
                name=args.profile,
                decode_graph=args.decode_graph,
                prefill_graph=args.prefill_graph,
                paged_decode=args.paged_decode,
            ),
        )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
