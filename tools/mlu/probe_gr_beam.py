# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run eager catalog Beam from installed wheels on Qwen3 or OneRec Video."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from importlib import metadata
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from vllm_gr.constraints.artifact import save_constraint_table_artifact
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
from vllm_gr.constraints.versioned_table import current_backend
from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchEngineError
from vllm_gr.entrypoints.gr import GRLLM
from vllm_gr.sampling_params import BeamSearchParams
from vllm_gr.v1.beam.dispatch import GR_RETIRE_RESULT_ATTR, GR_WORKER_RESULT_ATTR

WIDTH = 4
BLOCK_SIZE = 16
SCORE_TOLERANCE = {"qwen3": 0.1, "onerec": 0.2}
SID_BEGIN = "<|sid_begin|>"
SID_END = "<|sid_end|>"
PUBLIC_VIDEO_SIDS = (
    ("<s_a_346>", "<s_b_6566>", "<s_c_5603>"),
    ("<s_a_2396>", "<s_b_1236>", "<s_c_5292>"),
    ("<s_a_2396>", "<s_b_1383>", "<s_c_5759>"),
    ("<s_a_2396>", "<s_b_719>", "<s_c_5003>"),
)


@dataclass(frozen=True)
class ProbeProfile:
    name: str = "qwen3"
    width: int = WIDTH
    sid_catalog: Path | None = None
    decode_graph: bool = False
    qwen_separated_catalog: bool = False
    prefill_graph: bool = False
    paged_decode: bool = False

    @property
    def boundary_tokens(self):
        return {"begin_token": SID_BEGIN, "end_token": SID_END} if self.name == "onerec" else {}

    @property
    def catalog_source(self):
        if self.sid_catalog is not None:
            with self.sid_catalog.open("rb") as file:
                return "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()
        if self.qwen_separated_catalog:
            return "synthetic-separated"
        return "public-video-examples" if self.name == "onerec" else "synthetic"

    @property
    def exact_cross_mode_rank(self):
        return self.name != "qwen3" or self.width <= WIDTH or self.qwen_separated_catalog


DEFAULT_PROFILE = ProbeProfile()


def add_profile_arguments(parser):
    parser.add_argument("--profile", choices=("qwen3", "onerec"), default="qwen3")
    parser.add_argument("--width", type=int, choices=(1, 4, 32, 128), default=WIDTH)
    parser.add_argument(
        "--decode-graph", action="store_true", help="Enable MLU Decode graph replay"
    )
    parser.add_argument(
        "--prefill-graph", action="store_true", help="Enable MLU Prefill graph replay"
    )
    parser.add_argument("--paged-decode", action="store_true", help="Use single-pass paged Decode")
    parser.add_argument(
        "--sid-catalog",
        type=Path,
        help="OneRec SID catalog as token sequences or a compiled triples JSON document",
    )
    parser.add_argument(
        "--qwen-separated-catalog",
        action="store_true",
        help="Use the four-path exact-rank catalog with a wider Qwen engine",
    )


def resolve_profile(parser, args):
    if args.sid_catalog is not None and args.profile != "onerec":
        parser.error("--sid-catalog requires --profile onerec")
    if args.decode_graph and args.width != WIDTH:
        parser.error("--decode-graph requires --width 4")
    if args.paged_decode and args.width != WIDTH:
        parser.error("--paged-decode requires --width 4")
    if args.prefill_graph and not args.decode_graph:
        parser.error("--prefill-graph requires --decode-graph")
    if args.qwen_separated_catalog and (args.profile != "qwen3" or args.width <= WIDTH):
        parser.error("--qwen-separated-catalog requires Qwen3 with width 32 or 128")
    if (
        args.profile == "onerec"
        and args.width > len(PUBLIC_VIDEO_SIDS)
        and args.sid_catalog is None
    ):
        parser.error("OneRec widths above four require --sid-catalog")
    return ProbeProfile(
        name=args.profile,
        width=args.width,
        sid_catalog=args.sid_catalog,
        decode_graph=args.decode_graph,
        qwen_separated_catalog=args.qwen_separated_catalog,
        prefill_graph=args.prefill_graph,
        paged_decode=args.paged_decode,
    )


def _qwen3_triples(tokenizer, width):
    words = ("The", " red", " blue", " green", " yellow", ".", "!", "?", ",")
    token_ids = [tokenizer.encode(word, add_special_tokens=False) for word in words]
    assert all(len(ids) == 1 for ids in token_ids)
    tokens = [tokenizer.convert_ids_to_tokens(ids[0]) for ids in token_ids]
    if width <= WIDTH:
        return [(tokens[0], tokens[1 + row], tokens[5 + row]) for row in range(width)]
    words = sorted(
        word
        for word in tokenizer.get_vocab()
        if word.isascii() and word.islower() and word.isalpha()
    )
    return [(tokens[0], word, tokens[5]) for word in words[:width]]


def _onerec_triples(profile):
    if profile.sid_catalog is None:
        return PUBLIC_VIDEO_SIDS[: profile.width]
    raw = json.loads(profile.sid_catalog.read_text())
    entries = raw.get("triples") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise TypeError("OneRec catalog must be a SID sequence list or compiled triples JSON")
    fields = ("a", "b", "c")
    if isinstance(raw, dict):
        entries = [
            [entry.get(field) for field in fields] if isinstance(entry, dict) else entry
            for entry in entries
        ]
    wrapped = bool(entries) and isinstance(entries[0], list) and len(entries[0]) == 5
    sentinels = {"begin_token": SID_BEGIN, "end_token": SID_END} if wrapped else {}
    document = compile_relations_json(entries, **sentinels)
    triples = [
        tuple(entry[field] for field in fields) for entry in document["triples"][: profile.width]
    ]
    required = ("<s_a_", "<s_b_", "<s_c_")
    if any(
        not token.startswith(prefix)
        or not token.endswith(">")
        or not token[len(prefix) : -1].isdigit()
        for triple in triples
        for token, prefix in zip(triple, required, strict=True)
    ):
        raise ValueError("OneRec catalog must contain ordered Video SID token triples")
    return triples


def fixture(tokenizer, model, directory, profile=DEFAULT_PROFILE):
    vocab_size = json.loads((model / "config.json").read_text())["vocab_size"]
    if profile.name == "onerec":
        triples = _onerec_triples(profile)
    else:
        triples = _qwen3_triples(
            tokenizer, WIDTH if profile.qwen_separated_catalog else profile.width
        )
    expected = {tuple(tokenizer.convert_tokens_to_ids(list(triple))) for triple in triples}
    if not expected or len(expected) != len(triples):
        raise ValueError("Catalog must compile to distinct token triples")
    tok_digest = compute_tokenizer_digest(tokenizer)
    compiler = ConstraintTableArtifactCompiler(tokenizer, vocab_size, tokenizer_digest=tok_digest)
    path = directory / "catalog.safetensors"
    digest = save_constraint_table_artifact(compiler.compile(compile_relations_json(triples)), path)
    return expected, path, digest, tok_digest


def engine_options(model, width=WIDTH):
    options = {
        "model": str(model),
        "tokenizer": str(model),
        "dtype": "bfloat16",
        "enforce_eager": True,
        "enable_chunked_prefill": False,
        "async_scheduling": True,
        "enable_prefix_caching": True,
        "max_model_len": 256,
        "max_num_batched_tokens": 256,
        "max_num_seqs": max(width, WIDTH),
        "max_logprobs": max(width, WIDTH),
        "block_size": BLOCK_SIZE,
        "disable_log_stats": True,
        "seed": 0,
    }
    if os.environ.get("MLU_SMOKE_AUTO_KV_BUDGET") != "1":
        options["kv_cache_memory_bytes"] = 256 * 1024**2
    return options


def beam_profile(
    artifact,
    artifact_digest,
    tokenizer_digest,
    width=WIDTH,
    *,
    decode_graph=False,
    prefill_graph=False,
    paged_decode=False,
):
    gr = {
        "beam_width": [width] * 3,
        "candidate_width": [width] * 3,
        "max_decode_steps": 3,
        "beam_batch_sizes": [1],
        "beam_graph_enabled": decode_graph,
        "prefill_graph_enabled": prefill_graph,
        "head_slice": 0,
        "constraint_mode": "table",
        "constraint_table": {
            "backend": "platform",
            "format": "constraint_table_v1",
            "path": str(artifact),
            "max_top_k": width,
            "digests": {"artifact": artifact_digest, "tokenizer": tokenizer_digest},
        },
    }
    if paged_decode:
        gr["backend_options"] = {"mlu": {"paged_decode": True}}
    return gr


class BeamProbeExtension:
    def begin_beam_trace(self):
        worker = getattr(self, "worker", self)
        runner = worker.model_runner
        runner._probe_receipts = []
        runner._probe_prefill = []
        runner._probe_forward_rows = []
        runner._probe_failures = []
        runner._probe_retirement = None
        runner._probe_fail_prefill = False
        runner._probe_previous_graph = runner.gr_graph_status()
        torch.mlu.reset_peak_memory_stats(runner.device)
        execute = runner.execute_gr_stage
        sample = runner.sample_gr_stage
        retire = runner.retire_gr_stage

        def observe_execute(scheduled, *args, **kwargs):
            result = execute(scheduled, *args, **kwargs)
            owner = runner._gr_owner
            stage = owner.last_stage
            if owner.logits is not None:
                runner._probe_forward_rows.append(
                    {"physical": owner.logits.shape[0], "active": owner.state._active_count}
                )
            if stage.stage_index == 0:
                (request_id,) = stage.request_ids
                scheduled_tokens = scheduled.num_scheduled_tokens[request_id]
                assert scheduled.total_num_scheduled_tokens == scheduled_tokens
                assert stage.kv_blocks is not None
                (blocks,) = stage.kv_blocks
                prompt_pages = (stage.num_prompt_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
                runner._probe_prefill.append(
                    {
                        "scheduled_tokens": scheduled_tokens,
                        "cached_tokens": stage.num_prompt_tokens - scheduled_tokens,
                        "prompt_block_ids": blocks[:prompt_pages],
                    }
                )
                if runner._probe_fail_prefill:
                    runner._probe_fail_prefill = False
                    assert owner.logits is not None and owner.logits.device.type == "mlu"
                    with torch.inference_mode():
                        owner.logits.fill_(float("-inf"))
            return result

        def observe_sample(*args, **kwargs):
            result = sample(*args, **kwargs)
            (receipt,) = getattr(result, GR_WORKER_RESULT_ATTR).values()
            runner._probe_receipts.append(
                (receipt.owner_generation, receipt.stage_index, receipt.produced_token_count)
            )
            assert not receipt.resources_released, receipt
            if receipt.terminal_result is not None and receipt.terminal_result.failure is not None:
                runner._probe_failures.append(
                    (receipt.stage_index, receipt.terminal_result.failure.code)
                )
            return result

        def observe_retire(*args, **kwargs):
            result = retire(*args, **kwargs)
            receipt = getattr(result, GR_RETIRE_RESULT_ATTR)
            runner._probe_retirement = {
                "owner_generation": receipt.owner_generation,
                "retire_id": receipt.retire_id,
                "resources_released": receipt.released,
            }
            runner._probe_receipts.append(("retire",))
            return result

        runner.execute_gr_stage = observe_execute
        runner.sample_gr_stage = observe_sample
        runner.retire_gr_stage = observe_retire

    def fail_next_beam_prefill(self):
        worker = getattr(self, "worker", self)
        runner = worker.model_runner
        assert runner._gr_owner is None and not runner._probe_fail_prefill
        runner._probe_fail_prefill = True

    def read_beam_trace(self):
        worker = getattr(self, "worker", self)
        runner = worker.model_runner
        receipts, runner._probe_receipts = runner._probe_receipts, []
        prefill, runner._probe_prefill = runner._probe_prefill, []
        forward_rows, runner._probe_forward_rows = runner._probe_forward_rows, []
        failures, runner._probe_failures = runner._probe_failures, []
        retirement, runner._probe_retirement = runner._probe_retirement, None
        graph = runner.gr_graph_status()
        previous_graph, runner._probe_previous_graph = runner._probe_previous_graph, graph
        return {
            "receipts": receipts,
            "prefill_cached_tokens": [row["cached_tokens"] for row in prefill],
            "prefill": prefill,
            "forward_rows": forward_rows,
            "failures": failures,
            "retirement": retirement,
            "owner_released": runner._gr_owner is None,
            "native_requests": sorted(runner.req_states.req_id_to_index),
            "fault_armed": runner._probe_fail_prefill,
            "runner": type(runner).__name__,
            "kv_pool_type": type(runner._gr_attention_execution).__name__,
            "device_memory": {
                "peak_allocated_bytes": torch.mlu.max_memory_allocated(runner.device),
                "peak_reserved_bytes": torch.mlu.max_memory_reserved(runner.device),
                "private_kv_bytes": runner._gr_attention_execution.device_bytes,
                "catalog_bytes": current_backend(
                    runner.constraint_backend
                ).info.device_memory_bytes,
            },
            "graph": graph,
            "previous_graph": previous_graph,
        }

    def begin_native_logits(self, token_ids, vocab_size):
        worker = getattr(self, "worker", self)
        runner = worker.model_runner
        model = runner.model
        assert not hasattr(runner, "_probe_compute_logits")
        original = model.compute_logits
        runner._probe_compute_logits = original
        runner._probe_native_logits = []
        legal = torch.tensor(token_ids, dtype=torch.long, device=runner.device)

        def observe_logits(*args, **kwargs):
            logits = original(*args, **kwargs)
            assert logits is not None and logits.shape == (1, vocab_size)
            assert logits.device.type == "mlu"
            logprobs = logits[0].float().log_softmax(dim=0)
            runner._probe_native_logits.append(
                {
                    "shape": list(logits.shape),
                    "dtype": str(logits.dtype),
                    "device": str(logits.device),
                    "scores": logprobs.index_select(0, legal).cpu().tolist(),
                }
            )
            return logits

        model.compute_logits = observe_logits

    def read_native_logits(self):
        worker = getattr(self, "worker", self)
        runner = worker.model_runner
        runner.model.compute_logits = runner._probe_compute_logits
        observations = runner._probe_native_logits
        del runner._probe_compute_logits, runner._probe_native_logits
        assert len(observations) == 1, observations
        return observations[0]


def _native_prompt_scores(engine, prompt, params, children, paths, vocab_size):
    observations = []
    edge_scores = {}
    for prefix in sorted(children):
        tokens = sorted(children[prefix])
        engine.collective_rpc("begin_native_logits", args=(tokens, vocab_size))
        engine.generate([{"prompt_token_ids": [*prompt, *prefix]}], params, use_tqdm=False)
        (observation,) = engine.collective_rpc("read_native_logits")
        for token, score in zip(tokens, observation["scores"], strict=True):
            assert math.isfinite(score), observation
            edge_scores[(*prefix, token)] = np.float32(score)
        observations.append({"prefix": prefix, "tokens": tokens, **observation})

    scores = {
        path: float(sum((edge_scores[path[:offset]] for offset in range(1, 4)), np.float32(0)))
        for path in paths
    }
    return scores, observations


def native_scores(model, prompts, paths):
    """Score each independent prompt with ordinary full-vocabulary Prefill logits."""
    options = engine_options(model)
    options["enable_prefix_caching"] = False
    options["worker_extension_cls"] = f"{Path(__file__).stem}.BeamProbeExtension"
    vocab_size = json.loads((model / "config.json").read_text())["vocab_size"]
    children = defaultdict(set)
    for path in paths:
        for offset, token in enumerate(path):
            children[path[:offset]].add(token)

    engine = LLM(**options)
    try:
        params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
        return {
            length: _native_prompt_scores(engine, prompt, params, children, paths, vocab_size)
            for length, prompt in prompts.items()
        }
    finally:
        engine.llm_engine.engine_core.shutdown(timeout=20)


def _search(engine, prompt, profile, *, output_mode="compact"):
    boundaries = profile.boundary_tokens
    (result,) = engine.beam_search(
        [{"prompt_token_ids": prompt}],
        BeamSearchParams(
            beam_width=profile.width,
            max_tokens=3 + len(boundaries),
            temperature=0,
            ignore_eos=True,
            **boundaries,
        ),
        output_mode=output_mode,
    )
    return result


def _released_trace(engine, profile, *, failed=False):
    (trace,) = engine.collective_rpc("read_beam_trace")
    assert trace["owner_released"] and not trace["native_requests"], trace
    assert not trace["fault_armed"], trace
    assert trace["runner"] == "MLUGRModelRunner", trace
    if profile.paged_decode:
        assert trace["kv_pool_type"] == "MLUPagedBeamKVPool", trace
    assert len(trace["prefill"]) == 1, trace
    graph = trace["graph"]
    previous_graph = trace.pop("previous_graph")
    prefill = trace["prefill"][0]
    prompt_length = prefill["scheduled_tokens"] + prefill["cached_tokens"]
    if profile.decode_graph:
        before = previous_graph["replayed"]
        replayed = graph["replayed"]
        deltas = [
            replayed.get(key, 0) - before.get(key, 0)
            for key in (f"{prompt_length}:1", f"{prompt_length}:2")
        ]
        assert not graph["fallback"], trace
        if failed:
            assert replayed == before, trace
        else:
            assert graph["captured"][str(prompt_length)] == [1, 2], trace
            assert deltas == [1, 1], trace
        trace["decode_graph_replays"] = deltas
    else:
        assert graph == {"captured": {}, "fallback": {}}, trace
    if profile.prefill_graph:
        before = previous_graph["prefill"]
        after = graph["prefill"]
        assert after["replays"] - before["replays"] == 1, trace
        assert not after["fallback"], trace
        prefix = f"{prompt_length}:{prefill['scheduled_tokens']}:"
        (shape,) = (
            name
            for name, count in after["replayed"].items()
            if name.startswith(prefix) and count - before["replayed"].get(name, 0) == 1
        )
        trace["prefill_graph_replay_shape"] = shape
    receipts = [tuple(receipt) for receipt in trace["receipts"]]
    assert len(receipts) >= 2 and receipts[-1] == ("retire",), trace
    generation = receipts[0][0]
    assert trace["retirement"]["owner_generation"] == generation, trace
    assert trace["retirement"]["resources_released"], trace
    return trace, receipts[:-1], generation


def _success(engine, prompt, expected, label, profile, boundary_ids, *, output_mode="compact"):
    result = _search(engine, prompt, profile, output_mode=output_mode)
    if output_mode == "compact":
        sequences = [item.token_ids for item in result.sequences]
        scores = [float(item.cumulative_logprob) for item in result.sequences]
    else:
        assert all(item.tokens[: len(prompt)] == prompt for item in result.sequences)
        sequences = [tuple(item.tokens[len(prompt) :]) for item in result.sequences]
        scores = [float(item.cum_logprob) for item in result.sequences]
    assert len(sequences) == len(expected) <= profile.width, sequences
    assert set(sequences) == expected, sequences
    if boundary_ids:
        begin_id, end_id = boundary_ids
        assert all(item[0] == begin_id and item[-1] == end_id for item in sequences), sequences
    assert all(math.isfinite(score) for score in scores), scores
    assert scores == sorted(scores, reverse=True), scores
    assert all(item.finish_reason == "length" for item in result.sequences)
    trace, receipts, generation = _released_trace(engine, profile)
    assert receipts == [(generation, step, 1) for step in range(3)] and not trace["failures"], trace
    expected_rows = [1, profile.width, profile.width]
    assert [row["physical"] for row in trace["forward_rows"]] == expected_rows, trace
    return {
        "case": label,
        "prompt_length": len(prompt),
        "prompt_token_ids": prompt,
        "owner_generation": generation,
        "sequences": sequences,
        "scores": scores,
        "trace": trace,
    }


def _fail_prefill(engine, prompt, profile):
    engine.collective_rpc("fail_next_beam_prefill")
    try:
        _search(engine, prompt, profile)
    except BeamSearchEngineError as error:
        assert error.failure.code == "no_valid_beams", error.failure
    else:
        raise AssertionError("Expected no_valid_beams from the injected all-negative-infinity row")
    trace, receipts, generation = _released_trace(engine, profile, failed=True)
    assert [tuple(failure) for failure in trace["failures"]] == [(0, "no_valid_beams")], trace
    # The second dispatch slot may already contain one Decode when Prefill fails.
    assert 1 <= len(receipts) <= 2, trace
    assert receipts == [(generation, step, 0) for step in range(len(receipts))], trace
    return {"code": "no_valid_beams", "owner_generation": generation, "trace": trace}


def _compare_scores(reference, record, *, tolerance, exact_rank):
    """Check paired scores and report only near-tie inversions for dense fixtures."""
    observed = dict(zip(record["sequences"], record["scores"], strict=True))
    assert observed.keys() == reference.keys(), record["case"]
    errors = {path: abs(score - observed[path]) for path, score in reference.items()}
    worst = max(errors, key=errors.__getitem__)
    assert errors[worst] <= tolerance, (
        record["case"],
        worst,
        reference[worst],
        observed[worst],
        errors[worst],
        tolerance,
    )
    reference_paths = list(reference)
    if exact_rank:
        assert list(observed) == reference_paths, record["case"]
    positions = {path: index for index, path in enumerate(observed)}
    inversions = []
    for index, left in enumerate(reference_paths):
        for right in reference_paths[index + 1 :]:
            if positions[left] > positions[right]:
                gap = reference[left] - reference[right]
                assert gap <= errors[left] + errors[right] + 1e-8, (
                    record["case"],
                    left,
                    right,
                    gap,
                )
                inversions.append(gap)
    return {
        "case": record["case"],
        "max_absolute_score_error": errors[worst],
        "rank_inversions": len(inversions),
        "max_inverted_pair_gap": max(inversions, default=0.0),
        "minimum_reference_rank_gap": min(
            (reference[high] - reference[low] for high, low in pairwise(reference_paths)),
            default=None,
        ),
    }


def _compare_native_prompts(model, paths, records, boundary_ids, *, tolerance, exact_rank):
    prompts = {}
    for record in records:
        prompt = record["prompt_token_ids"]
        if boundary_ids:
            prompt = [*prompt, boundary_ids[0]]
        length = len(prompt)
        assert prompts.setdefault(length, prompt) == prompt, record["case"]

    references = {}
    ordered_scores = {}
    for length, (scores, logits) in native_scores(model, prompts, paths).items():
        if exact_rank:
            assert len(set(scores.values())) == len(paths), scores
        native_order = sorted(scores, key=scores.__getitem__, reverse=True)
        public_order = (
            [(boundary_ids[0], *path, boundary_ids[1]) for path in native_order]
            if boundary_ids
            else native_order
        )
        ranked_scores = [scores[path] for path in native_order]
        ordered_scores[length] = dict(zip(public_order, ranked_scores, strict=True))
        references[length] = {
            "sequences": native_order,
            "scores": ranked_scores,
            "logits": logits,
        }

    audits = []
    for record in records:
        length = len(record["prompt_token_ids"]) + int(bool(boundary_ids))
        audits.append(
            {
                **_compare_scores(
                    ordered_scores[length], record, tolerance=tolerance, exact_rank=exact_rank
                ),
                "effective_prompt_length": length,
            }
        )
    cache_reference = references.pop(BLOCK_SIZE + 1)
    return {**cache_reference, "page_boundary": references}, audits


def fixture_prompts(tokenizer, profile):
    if profile.boundary_tokens:
        source_text = f"Video history: {SID_BEGIN}{''.join(PUBLIC_VIDEO_SIDS[0])}{SID_END}. "
        source_text += "Recommend the next video. "
        prompt_boundary = BLOCK_SIZE - 1
    else:
        source_text = "A catalog lookup returns three successive identifiers. "
        prompt_boundary = BLOCK_SIZE
    source = tokenizer.encode(source_text * 8)
    assert len(source) >= BLOCK_SIZE + 1
    boundary_prompt = [
        next(token for token in source if token != source[0]),
        *source[1:prompt_boundary],
    ]
    return boundary_prompt, source[: prompt_boundary + 1]


def run(model, directory, *, check_reference, exercise_failure=False, profile=DEFAULT_PROFILE):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    paths, artifact, artifact_digest, tokenizer_digest = fixture(
        tokenizer, model, directory, profile
    )
    if profile.boundary_tokens:
        begin_id, end_id = tokenizer.convert_tokens_to_ids([SID_BEGIN, SID_END])
        boundary_ids = (begin_id, end_id)
        expected = {(begin_id, *path, end_id) for path in paths}
    else:
        boundary_ids = ()
        expected = paths
    boundary_prompt, cache_prompt = fixture_prompts(tokenizer, profile)
    options = engine_options(model, profile.width)
    options["attention_config"] = {"backend": "CUSTOM"}
    options["worker_extension_cls"] = f"{Path(__file__).stem}.BeamProbeExtension"
    records = []
    failure = None
    with GRLLM(
        **options,
        gr=beam_profile(
            artifact,
            artifact_digest,
            tokenizer_digest,
            profile.width,
            decode_graph=profile.decode_graph,
            prefill_graph=profile.prefill_graph,
            paged_decode=profile.paged_decode,
        ),
    ) as engine:
        engine.collective_rpc("begin_beam_trace")
        for label, prompt in (
            ("below_boundary", boundary_prompt[:-1]),
            ("at_boundary", boundary_prompt),
            ("cold", cache_prompt),
            ("cached", cache_prompt),
        ):
            records.append(_success(engine, prompt, expected, label, profile, boundary_ids))
        if exercise_failure:
            failure = _fail_prefill(engine, cache_prompt, profile)
            records.append(
                _success(engine, cache_prompt, expected, "after_failure", profile, boundary_ids)
            )
        if boundary_ids:
            records.append(
                _success(
                    engine,
                    cache_prompt,
                    expected,
                    "full_output",
                    profile,
                    boundary_ids,
                    output_mode="full",
                )
            )

    generations = [record["owner_generation"] for record in records]
    if failure is not None:
        generations.append(failure["owner_generation"])
    assert len(set(generations)) == len(generations), generations
    prefill = [record["trace"]["prefill"][0] for record in records[:4]]
    assert [entry["scheduled_tokens"] for entry in prefill] == [15, 16, 17, 1], prefill
    assert [entry["cached_tokens"] for entry in prefill] == [0, 0, 0, BLOCK_SIZE], prefill
    assert prefill[2]["prompt_block_ids"][0] == prefill[3]["prompt_block_ids"][0], prefill
    cold, cached, *replayed = records[2:]
    tolerance = SCORE_TOLERANCE[profile.name]
    # Cold Prefill and a cache hit use different BF16 native Attention paths.
    # Qualify both against full-vocabulary scores and check tighter replay on hits.
    cache_audit = _compare_scores(
        dict(zip(cold["sequences"], cold["scores"], strict=True)),
        cached,
        tolerance=tolerance,
        exact_rank=profile.exact_cross_mode_rank,
    )
    warm_scores = dict(zip(cached["sequences"], cached["scores"], strict=True))
    replay_audits = [
        _compare_scores(warm_scores, record, tolerance=0.05, exact_rank=True) for record in replayed
    ]
    if profile.qwen_separated_catalog:
        assert cache_audit["minimum_reference_rank_gap"] > 2 * tolerance, cache_audit
    reference_error = None
    native_reference = None
    reference_audits = []
    if check_reference:
        native_reference, reference_audits = _compare_native_prompts(
            model,
            paths,
            records,
            boundary_ids,
            tolerance=tolerance,
            exact_rank=profile.exact_cross_mode_rank,
        )
        if profile.qwen_separated_catalog:
            assert all(
                audit["minimum_reference_rank_gap"] > 2 * tolerance
                for audit in reference_audits
                if audit["effective_prompt_length"] == BLOCK_SIZE + 1
            ), reference_audits
        reference_error = max(audit["max_absolute_score_error"] for audit in reference_audits)
    return {
        "status": "passed",
        "profile": profile.name,
        "width": profile.width,
        "decode_graph": profile.decode_graph,
        "prefill_graph": profile.prefill_graph,
        "paged_decode": profile.paged_decode,
        "catalog_paths": len(paths),
        "catalog_source": profile.catalog_source,
        "boundary_token_ids": boundary_ids,
        "torch_mlu_ops": metadata.version("torch_mlu_ops"),
        "artifact_digest": artifact_digest,
        "tokenizer_digest": tokenizer_digest,
        "bf16_cumulative_score_tolerance": tolerance,
        "cold_cached_score_max_abs_error": cache_audit["max_absolute_score_error"],
        "native_score_max_abs_error": reference_error,
        "rank_audit": {
            "exact_cross_mode_rank": profile.exact_cross_mode_rank,
            "cold_cached": cache_audit,
            "warm_replay": replay_audits,
            "native_reference": reference_audits,
        },
        "native_reference": native_reference,
        "failure": failure,
        "requests": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--native-reference", action="store_true")
    parser.add_argument("--exercise-failure", action="store_true")
    add_profile_arguments(parser)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization to enable Beam checks")
    profile = resolve_profile(parser, args)
    with TemporaryDirectory(prefix="mlu-beam-") as directory:
        report = run(
            args.model,
            Path(directory),
            check_reference=args.native_reference,
            exercise_failure=args.exercise_failure,
            profile=profile,
        )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
