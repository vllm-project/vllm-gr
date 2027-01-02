# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Profile IID decode or measure fresh-seed offline throughput on RecIF Video (one CUDA GPU)."""

import argparse
import hashlib
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from benchmarks.baseline import read_baseline, write_json
from benchmarks.beam_search.compare_latency_ab import artifact_workload_digest
from benchmarks.beam_search.compare_recall_baseline import recall_baseline_path
from benchmarks.beam_search.recall_diagnostics import (
    prompt_workload_digest,
    token_digest,
)
from benchmarks.open_one_rec.offline_ab import (
    file_sha256,
    prefix_cache_counters,
    resolve_model,
    runtime_source,
    selection_digests,
)
from benchmarks.open_one_rec.open_one_rec_loader import DataLoaderWrapper
from vllm_gr import GRLLM
from vllm_gr.constraints.artifact import load_constraint_table_artifact
from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest


class IIDProfileWorker:
    """Worker extension for the benchmark engine, including its unmerged control."""

    def iid_select_arm(self, shared: bool) -> None:
        """Only the control bypasses prefix grouping, and only before Decode."""
        from vllm_gr.v1.worker.cuda import gpu_iid_sampling as iid

        if getattr(self, "_iid_control", None) is not None:
            self._iid_control.stop()
            self._iid_control = None
        if not shared:
            sample, group = iid.GPUIIDSampling.sample, iid._group_draws

            def keep_every_draw(parents, columns, degree):
                return parents, columns, torch.ones_like(parents)

            def unmerged(sampler, logits, step, temperature):
                if step == 2:
                    return sample(sampler, logits, step, temperature)
                iid._group_draws = keep_every_draw
                try:
                    return sample(sampler, logits, step, temperature)
                finally:
                    iid._group_draws = group

            self._iid_control = patch.object(iid.GPUIIDSampling, "sample", unmerged)
            self._iid_control.start()
        torch.accelerator.synchronize()

    def iid_profile_arm(self, shared: bool) -> list[int]:
        from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import GPUBeamStageRunner

        self.iid_select_arm(shared)
        if not hasattr(self, "_iid_marks"):
            self._iid_marks = []
            execute = GPUBeamStageRunner.execute

            def execute_with_boundary(runner, *args, **kwargs):
                output = execute(runner, *args, **kwargs)
                if runner.previous.stage_index == 0:
                    torch.cuda.current_stream().synchronize()
                    self._iid_marks.append(time.monotonic_ns())
                return output

            self._iid_boundary = patch.object(GPUBeamStageRunner, "execute", execute_with_boundary)
            self._iid_boundary.start()
        marks, self._iid_marks = self._iid_marks, []
        return marks

    def iid_finish(self) -> None:
        if hasattr(self, "_iid_marks"):
            self._iid_boundary.stop()
            del self._iid_marks
        self.iid_select_arm(True)


def load_video_prompts(dataset_path, tokenizer, reference):
    if file_sha256(dataset_path / "video/video_test.parquet") != reference["source_sha256"]:
        raise ValueError("expected the full RecIF Video test split")
    # The reference fingerprints all 1,000 prompts together. Verify the ordered
    # token IDs before taking the same 24-row subset for both timing arms.
    ids = reference["sample_ids"]
    loaded = DataLoaderWrapper(tokenizer=tokenizer, data_dir=str(dataset_path)).load_data(
        "video", split="test", sample_ids=ids
    )
    prompts = [tokenizer.encode(loaded[str(i)]["prompt"], add_special_tokens=False) for i in ids]
    digest = prompt_workload_digest(
        (token_digest(tokens) for tokens in prompts),
        tokenizer.convert_tokens_to_ids("<|sid_begin|>"),
        tokenizer.convert_tokens_to_ids("<|sid_end|>"),
    )
    if digest != reference["prompt_workload_digest"]:
        raise ValueError("tokenized prompts differ from the OneRec Video baseline")
    return ids[:24], prompts[:24]


def profile(llm, groups, draws, policy):
    batch = len(groups[0])
    rows = []
    for phase, shared in enumerate((False, True, True, False)):
        llm.collective_rpc("iid_profile_arm", args=(shared,))
        starts, ends = [], []
        for i in range(max(12, len(groups))):
            j = i % len(groups)
            starts.append(time.monotonic_ns())
            results = llm.sample_sids_batch(groups[j], draws, seed=1089 + j, **policy)
            ends.append(time.monotonic_ns())
            if len(results) != batch or any(
                sum(result.counts.values()) != draws for result in results
            ):
                raise RuntimeError("incomplete IID result")
        (marks,) = llm.collective_rpc("iid_profile_arm", args=(shared,))
        for start, boundary, end in zip(starts, marks, ends, strict=True):
            if not start < boundary < end:
                raise RuntimeError("expected the client and worker to share a host monotonic clock")
            rows.append(
                {
                    "phase": phase,
                    "shared": shared,
                    "post_prefill_ms": (end - boundary) / 1e6,
                    "request_ms": (end - start) / 1e6,
                }
            )
    summary = {
        str(arm): statistics.mean(r["post_prefill_ms"] for r in rows if r["shared"] == arm)
        for arm in (False, True)
    }
    print(f"Post-prefill mean: {summary['False']:.2f} ms unmerged, {summary['True']:.2f} ms shared")
    return {"mean_ms": summary, "observations": rows}


def check_bags(bags, batch, draws, table):
    """Check every count and catalog path on the host, outside the timed window."""
    if len(bags) != batch or any(
        sum(bag.counts.values()) != draws or min(bag.counts.values()) < 1 for bag in bags
    ):
        raise RuntimeError("incomplete IID result")
    sids = np.asarray([sid for bag in bags for sid in bag.counts], dtype=np.int64)
    vocab = table.metadata.vocab_size
    if np.any(sids < 0) or np.any(sids >= vocab):
        raise RuntimeError("invalid token")
    keys = sids[:, 0] * vocab + sids[:, 1]
    indices = np.searchsorted(table.prefix1_pair_keys, keys)
    if np.any(indices >= len(table.prefix1_pair_keys)) or np.any(
        table.prefix1_pair_keys[indices] != keys
    ):
        raise RuntimeError("invalid catalog prefix")
    for i, token in zip(indices, sids[:, 2], strict=True):
        left, right = table.prefix2_value_offsets[i : i + 2]
        if token not in table.prefix2_values[left:right]:
            raise RuntimeError("invalid catalog leaf")
    return hashlib.sha256(repr([sorted(bag.counts.items()) for bag in bags]).encode()).hexdigest()


def throughput(llm, groups, draws, policy, table, num_seeds):
    """Time back-to-back public calls, including Prefill and result delivery."""
    windows = []
    batch = len(groups[0])
    for block in range(num_seeds // 24):
        # ABBA pairs each half-block across arms and alternates which arm goes first.
        for phase, shared in enumerate((False, True, True, False)):
            llm.collective_rpc("iid_select_arm", args=(shared,))
            offset = 24 * block + 12 * (phase // 2)
            work = [(i % len(groups), 10000 + i) for i in range(offset, offset + 12)]
            before = prefix_cache_counters(llm)
            batches, latency = [], []
            start = time.perf_counter_ns()
            for j, seed in work:
                t0 = time.perf_counter_ns()
                batches.append(llm.sample_sids_batch(groups[j], draws, seed=seed, **policy))
                latency.append((time.perf_counter_ns() - t0) / 1e6)
            elapsed = (time.perf_counter_ns() - start) / 1e9
            after = prefix_cache_counters(llm)
            expected = sum(len(t) + 1 for j, _ in work for t in groups[j])
            hits = None
            if before is not None and after is not None and after[0] - before[0] == expected:
                delta = after[1] - before[1]
                if 0 <= delta <= expected:
                    hits = delta
            hashes = [check_bags(bags, batch, draws, table) for bags in batches]
            # Reconstruct rectangular widths from the returned paths. The control
            # keeps one row per draw even if its final bag contains duplicates.
            widths = [
                [max(bag.rows_per_stage[k] for bag in bags) for k in (1, 2)]
                if shared
                else [draws, draws]
                for bags in batches
            ]
            windows.append(
                {
                    "block": block,
                    "phase": phase,
                    "shared": shared,
                    "work": work,
                    "users": len(work) * batch,
                    "elapsed_s": elapsed,
                    "service_ms": latency,
                    "widths_from_bags": widths,
                    "total_input_tokens": expected,
                    "verified_cache_hits": hits,
                    "bag_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(),
                }
            )

    rates = {}
    for shared, name in ((False, "unmerged"), (True, "shared")):
        arm = [w for w in windows if w["shared"] == shared]
        rates[name] = sum(w["users"] for w in arm) / sum(w["elapsed_s"] for w in arm)
    speedup = rates["shared"] / rates["unmerged"]
    print(
        f"Histories/s: {rates['unmerged']:.2f} unmerged, {rates['shared']:.2f} shared ({speedup:.3f}x)"
    )
    return {"num_seeds": num_seeds, "users_per_s": rates, "speedup": speedup, "windows": windows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("profile", "throughput"), default="profile")
    parser.add_argument("--num-seeds", type=int, help="Paired seeds for throughput (default 240)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-path", type=Path, required=True, help="RecIF benchmark_data/")
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--cache", choices=("cold", "hot"), default="hot")
    parser.add_argument("--kv-gib", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "throughput":
        if args.num_seeds is None:
            args.num_seeds = 240
        if args.num_seeds <= 0 or args.num_seeds % 24:
            parser.error("--num-seeds must be a positive multiple of 24")
    elif args.num_seeds is not None:
        parser.error("--num-seeds requires --mode throughput")
    reference = read_baseline(recall_baseline_path("cuda"))["tasks"]["video"]
    revision = None if Path(args.model).is_dir() else reference["model_revision"]
    model, model_revision = resolve_model(args.model, revision)
    if not model_revision.startswith("sha256:") and model_revision != reference["model_revision"]:
        raise ValueError("model snapshot differs from the OneRec Video baseline")
    tok = AutoTokenizer.from_pretrained(model)
    generation = GenerationConfig.from_pretrained(model)
    table_digest = "sha256:" + file_sha256(args.table)
    tokenizer_digest = compute_tokenizer_digest(tok)
    constraint_digest = artifact_workload_digest(
        args.table.parent,
        {"artifact_digest": table_digest, "tokenizer_digest": tokenizer_digest},
        artifact_path=args.table,
    )
    if constraint_digest != reference["constraint_workload_digest"]:
        raise ValueError("constraint table differs from the full OneRec Video catalog")
    row_ids, prompts = load_video_prompts(args.dataset_path, tok, reference)
    batch = args.batch_size
    groups = [prompts[i : i + batch] for i in range(0, len(prompts), batch)]
    prefill_budget = max(sum(len(prompt) + 1 for prompt in group) for group in groups)
    draws = 128
    gr = {
        "beam_width": [draws] * 3,
        "candidate_width": [draws] * 3,
        "beam_batch_sizes": [batch],
        "max_decode_steps": 3,
        "worker_decision": True,
        "beam_graph_enabled": False,
        "prefill_graph_enabled": False,
        "constraint_mode": "table",
        "constraint_table": {
            "backend": "cuda",
            "max_top_k": draws,
            "format": "constraint_table_v1",
            "path": str(args.table.resolve()),
            "digests": {"artifact": table_digest, "tokenizer": tokenizer_digest},
        },
    }
    policy = dict(
        temperature=1.0 if generation.temperature is None else generation.temperature,
        top_k=0 if generation.top_k is None else generation.top_k,
        top_p=1.0 if generation.top_p is None else generation.top_p,
    )
    if args.mode == "throughput":
        table = load_constraint_table_artifact(
            args.table,
            expected_digest=table_digest,
            expected_tokenizer_digest=tokenizer_digest,
            expected_vocab_size=AutoConfig.from_pretrained(model).vocab_size,
        )
    with GRLLM(
        model=str(model),
        gr=gr,
        dtype="bfloat16",
        attention_config={"backend": "CUSTOM"},
        compilation_config={"ir_enable_torch_wrap": False},
        async_scheduling=True,
        enforce_eager=True,
        generation_config="vllm",
        enable_prefix_caching=args.cache == "hot",
        enable_chunked_prefill=False,
        kv_cache_memory_bytes=args.kv_gib * 2**30,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_batched_tokens=max(22000, prefill_budget),
        max_model_len=max(map(len, prompts)) + 6,
        max_num_seqs=128,
        max_logprobs=draws,
        disable_log_stats=args.mode == "profile",
        worker_extension_cls="benchmarks.open_one_rec.profile_iid_sampling.IIDProfileWorker",
    ) as llm:
        arm = "iid_profile_arm" if args.mode == "profile" else "iid_select_arm"
        warmup = [1089 + j for j in range(len(groups))]
        try:
            for shared in (False, True):
                llm.collective_rpc(arm, args=(shared,))
                for group, seed in zip(groups, warmup, strict=True):
                    llm.sample_sids_batch(group, draws, seed=seed, **policy)
            if args.mode == "profile":
                results = profile(llm, groups, draws, policy)
            else:
                results = throughput(llm, groups, draws, policy, table, args.num_seeds)
        finally:
            llm.collective_rpc("iid_finish")
    write_json(
        args.output,
        {
            "runtime": {
                **runtime_source(),
                "vllm": version("vllm"),
                "triton": version("triton"),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(),
                "runner": "v2",
                "dtype": "bfloat16",
                "async_scheduling": True,
                "enforce_eager": True,
            },
            "benchmark_sha256": file_sha256(Path(__file__)),
            "model_revision": model_revision,
            "source_sha256": reference["source_sha256"],
            "artifact_digest": table_digest,
            "tokenizer_digest": tokenizer_digest,
            "constraint_workload_digest": constraint_digest,
            "selection": selection_digests([str(i) for i in row_ids], prompts),
            "batch": batch,
            "cache": args.cache,
            "num_samples": draws,
            "sample_ids": row_ids,
            "sampling": policy,
            "kv_gib": args.kv_gib,
            "mode": args.mode,
            "warmup": warmup,
            **results,
        },
    )


if __name__ == "__main__":
    main()
