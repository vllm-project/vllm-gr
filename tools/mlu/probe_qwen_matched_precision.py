# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare saturated Qwen GR Beam with native BF16 logits at matched cache hits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from probe_gr_beam import (
    BLOCK_SIZE,
    SCORE_TOLERANCE,
    BeamProbeExtension,
    ProbeProfile,
    _success,
    beam_profile,
    engine_options,
    fixture,
)
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm_gr.entrypoints.gr import GRLLM

_MODES = ("cold", "cached")
_STAGES = 3
_TOLERANCE = SCORE_TOLERANCE["qwen3"]


def _collect_logits(logits, pairs):
    coords = torch.tensor([(row, path[-1]) for row, path in pairs], device=logits.device)
    rows, columns = coords.unbind(dim=1)
    logits = logits.float()
    raw = logits[rows, columns].tolist()
    scores = logits.log_softmax(dim=-1)[rows, columns].tolist()
    assert all(math.isfinite(score) for score in scores), pairs
    return [
        {"edge": path, "raw_logit": value, "logprob": score}
        for (_, path), value, score in zip(pairs, raw, scores, strict=True)
    ]


def _children(paths):
    children = defaultdict(set)
    for path in paths:
        for stage in range(_STAGES):
            children[tuple(path[:stage])].add(path[stage])
    return {prefix: sorted(tokens) for prefix, tokens in sorted(children.items())}


def _runtime():
    packages = ("vllm-gr", "vllm", "torch", "torch-mlu", "torch-mlu-ops")
    return {package: metadata.version(package) for package in packages}


class MatchedPrecisionExtension(BeamProbeExtension):
    def observe_native_edges(self, prefix, tokens, vocab_size):
        runner = getattr(self, "worker", self).model_runner
        model = runner.model
        original = model.compute_logits
        assert not hasattr(runner, "_matched_native_compute")
        runner._matched_native_compute = original
        runner._matched_edges = []
        pairs = [(0, (*prefix, token)) for token in tokens]

        def observe(*args, **kwargs):
            logits = original(*args, **kwargs)
            assert logits.shape == (1, vocab_size), logits.shape
            assert logits.dtype == torch.bfloat16 and logits.device.type == "mlu"
            runner._matched_edges.append(_collect_logits(logits, pairs))
            return logits

        model.compute_logits = observe

    def read_native_edges(self):
        runner = getattr(self, "worker", self).model_runner
        runner.model.compute_logits = runner._matched_native_compute
        del runner._matched_native_compute
        (edges,) = self.read_gr_edges()
        return edges

    def observe_gr_edges(self, paths, vocab_size):
        runner = getattr(self, "worker", self).model_runner
        execute = runner.execute_gr_stage
        children = _children(paths)
        runner._matched_edges = []

        def observe(scheduled, *args, **kwargs):
            result = execute(scheduled, *args, **kwargs)
            owner = runner._gr_owner
            logits = owner.logits
            stage = owner.last_stage.stage_index
            assert logits.shape[1] == vocab_size, logits.shape
            assert logits.dtype == torch.bfloat16 and logits.device.type == "mlu"
            state = owner.state
            prefixes = state._prefixes[: state._active_count, :stage].tolist() if stage else [[]]
            pairs = [
                (row, (*prefix, token))
                for row, prefix in enumerate(prefixes)
                for token in children[tuple(prefix)]
            ]
            runner._matched_edges.extend(_collect_logits(logits, pairs))
            return result

        runner.execute_gr_stage = observe

    def read_gr_edges(self):
        runner = getattr(self, "worker", self).model_runner
        edges, runner._matched_edges = runner._matched_edges, []
        return edges


def native_cases(model, width, prompt, paths, vocab_size, worker):
    """Score each legal edge with a measured 0-token and 16-token cache hit."""
    engine = LLM(**engine_options(model, width), worker_extension_cls=worker)
    cases = {mode: {"edges": [], "prefill": []} for mode in _MODES}
    params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
    try:
        for prefix, tokens in _children(paths).items():
            assert engine.reset_prefix_cache(), prefix
            inputs = {"prompt_token_ids": [*prompt, *prefix]}
            for mode, cached_tokens in zip(_MODES, (0, BLOCK_SIZE), strict=True):
                engine.collective_rpc("observe_native_edges", args=(prefix, tokens, vocab_size))
                (prediction,) = engine.generate([inputs], params, use_tqdm=False)
                assert prediction.num_cached_tokens == cached_tokens, (mode, prefix, prediction)
                (edges,) = engine.collective_rpc("read_native_edges")
                cases[mode]["edges"].extend(edges)
                cases[mode]["prefill"].append({"prefix": prefix, "cached_tokens": cached_tokens})
    finally:
        engine.llm_engine.engine_core.shutdown(timeout=20)
    return cases


def gr_cases(model, profile, prompt, paths, vocab_size, worker, gr):
    options = engine_options(model, profile.width)
    options["attention_config"] = {"backend": "CUSTOM"}
    options["worker_extension_cls"] = worker
    cases = {}
    with GRLLM(**options, gr=gr) as engine:
        engine.collective_rpc("observe_gr_edges", args=(paths, vocab_size))
        engine.collective_rpc("begin_beam_trace")
        for mode, cached_tokens in zip(_MODES, (0, BLOCK_SIZE), strict=True):
            record = _success(engine, prompt, set(paths), mode, profile, ())
            assert record["trace"]["prefill_cached_tokens"] == [cached_tokens], record["trace"]
            (record["edges"],) = engine.collective_rpc("read_gr_edges")
            cases[mode] = record
    return cases


def _errors(reference, observed):
    assert reference.keys() == observed.keys()
    difference = {path: abs(observed[path] - score) for path, score in reference.items()}
    worst = max(difference, key=difference.__getitem__)
    return {
        "max_abs": difference[worst],
        "mean_abs": sum(difference.values()) / len(difference),
        "worst_path": worst,
        "worst_reference": reference[worst],
        "worst_observed": observed[worst],
    }


def _edge_scores(case):
    return {tuple(edge["edge"]): edge["logprob"] for edge in case["edges"]}


def _cumulative(case, paths):
    edges = _edge_scores(case)
    return {
        path: float(
            sum(
                (np.float32(edges[path[:stage]]) for stage in range(1, _STAGES + 1)),
                np.float32(0),
            )
        )
        for path in paths
    }


def _rank_statistics(reference, observed):
    native_order = sorted(reference, key=reference.__getitem__, reverse=True)
    gr_positions = {path: index for index, path in enumerate(observed)}
    inverted = [
        reference[left] - reference[right]
        for index, left in enumerate(native_order)
        for right in native_order[index + 1 :]
        if gr_positions[left] > gr_positions[right]
    ]
    max_inverted_gap = max(inverted, default=0)
    return {
        "rank_inversions": len(inverted),
        "strict_rank_inversions": sum(gap > 0 for gap in inverted),
        "max_inverted_pair_gap": max_inverted_gap,
        "rank_within_tolerance": max_inverted_gap <= 2 * _TOLERANCE,
    }


def _paired_statistics(reference, observed, paths, *, require_exact_rank):
    native_scores = _cumulative(reference, paths)
    gr_scores = dict(zip(observed["sequences"], observed["scores"], strict=True))
    summed_gr_edges = _cumulative(observed, paths)
    assert _errors(summed_gr_edges, gr_scores)["max_abs"] < 1e-4

    by_stage = {}
    for name in ("raw_logit", "logprob"):
        for stage in range(1, _STAGES + 1):
            native_edges, gr_edges = [
                {
                    tuple(row["edge"]): row[name]
                    for row in case["edges"]
                    if len(row["edge"]) == stage
                }
                for case in (reference, observed)
            ]
            by_stage.setdefault(stage, {})[name] = _errors(native_edges, gr_edges)
    cumulative = _errors(native_scores, gr_scores)
    rank = _rank_statistics(native_scores, gr_scores)
    passed = cumulative["max_abs"] <= _TOLERANCE and rank["rank_within_tolerance"]
    if require_exact_rank:
        passed = passed and rank["strict_rank_inversions"] == 0
    return {
        "passed": passed,
        "cumulative": cumulative,
        **rank,
        "edges_by_stage": by_stage,
    }


def run(model, work, width, *, canonical_cold_reference=False, paged_decode=False):
    profile = ProbeProfile(width=width, paged_decode=paged_decode)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    paths, artifact, artifact_digest, tokenizer_digest = fixture(tokenizer, model, work, profile)
    paths = sorted(paths)
    assert len(paths) == width
    prompt = tokenizer.encode("A catalog lookup returns three successive identifiers. " * 8)[
        : BLOCK_SIZE + 1
    ]
    model_config = (model / "config.json").read_bytes()
    vocab_size = json.loads(model_config)["vocab_size"]
    worker = f"{Path(__file__).stem}.MatchedPrecisionExtension"
    profile_cfg = beam_profile(
        artifact, artifact_digest, tokenizer_digest, width, paged_decode=paged_decode
    )
    observations = gr_cases(model, profile, prompt, paths, vocab_size, worker, profile_cfg)
    reference = native_cases(model, width, prompt, paths, vocab_size, worker)
    comparisons = {
        mode: _paired_statistics(
            reference["cold" if canonical_cold_reference else mode],
            observations[mode],
            paths,
            require_exact_rank=canonical_cold_reference,
        )
        for mode in _MODES
    }
    native_cache_drift = _errors(*(_cumulative(reference[mode], paths) for mode in _MODES))
    gr_paths = [
        dict(zip(observations[mode]["sequences"], observations[mode]["scores"], strict=True))
        for mode in _MODES
    ]
    gr_cache_drift = _errors(*gr_paths)
    passed = all(row["passed"] for row in comparisons.values())
    if canonical_cold_reference:
        gr_cache_drift.update(_rank_statistics(*gr_paths))
        gr_cache_drift["passed"] = (
            gr_cache_drift["max_abs"] <= _TOLERANCE
            and gr_cache_drift["strict_rank_inversions"] == 0
        )
        passed = passed and gr_cache_drift["passed"]
    return {
        "status": "passed" if passed else "accuracy_failed",
        "model": "Qwen3-0.6B",
        "model_config_sha256": hashlib.sha256(model_config).hexdigest(),
        "width": width,
        "paged_decode": paged_decode,
        "prompt": prompt,
        "vocab_size": vocab_size,
        "catalog_digest": artifact_digest,
        "tokenizer_digest": tokenizer_digest,
        "tolerance": _TOLERANCE,
        "reference_mode": "canonical_cold" if canonical_cold_reference else "matched_cache",
        "runtime": _runtime(),
        "visible_mlu_devices": os.environ.get("MLU_VISIBLE_DEVICES"),
        "native_cache_drift": native_cache_drift,
        "gr_cache_drift": gr_cache_drift,
        "paired": comparisons,
        "native": reference,
        "gr": observations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--width", required=True, type=int, choices=(32, 128))
    parser.add_argument("--paged-decode", action="store_true")
    parser.add_argument(
        "--canonical-cold-reference",
        action="store_true",
        help="Check both GR cache modes against native cold scores and require stable GR ranking",
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="qwen-mlu-matched-") as directory:
        report = run(
            args.model,
            Path(directory),
            args.width,
            canonical_cold_reference=args.canonical_cold_reference,
            paged_decode=args.paged_decode,
        )
    print(json.dumps(report))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
