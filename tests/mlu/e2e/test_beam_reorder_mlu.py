# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare Cambricon eager Beam with scores from native full prefixes."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import torch

    from vllm_gr.entrypoints.beam_search.client import BeamSearchClient
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest, BeamBatchResult

pytestmark = [pytest.mark.l3, pytest.mark.mlu_test, pytest.mark.model_test, pytest.mark.slow]

_ONEREC_REVISION = "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"
_SCORE_ABS_TOL = 0.2
_BEGIN = "<|sid_begin|>"
_END = "<|sid_end|>"
_HISTORY = "Video history: <|sid_begin|><s_a_346><s_b_6566><s_c_5603><|sid_end|>. "
_PROMPT = _HISTORY + "Recommend the next video. "
# The three roots rank as 346, 23, 15 on the pinned OneRec fixture.
# Root 23's only second token loses to both children of roots 346 and 15.
_TRIPLES = (
    (346, 6566, 5603),
    (346, 18, 5603),
    (23, 4, 9),
    (15, 21, 26),
    (15, 3, 19),
)


class BeamReorderExtension:
    """Observe the production reorder and inject failures before or after KV writes."""

    def observe_private_kv(self) -> None:
        worker: Any = getattr(self, "worker", self)
        runner = worker.model_runner
        pool = runner._gr_attention_execution
        decode: Callable[[torch.Tensor, int, torch.Tensor, int], AbstractContextManager[None]] = (
            pool.decode
        )
        reorder = pool.reorder
        prefill: Callable[..., torch.Tensor] = runner._prefill_logits
        decode_logits: Callable[..., torch.Tensor] = runner._decode_logits
        self.active_counts: list[int] = []
        self.parent_trace: list[list[int]] = []
        self.failed_roots: list[int] = []
        self.failed_terminal_tokens: list[int] = []

        def trace_decode(
            blocks: torch.Tensor,
            prompt_length: int,
            active_rows: torch.Tensor,
            suffix_length: int,
        ) -> AbstractContextManager[None]:
            self.active_counts.append(sum(active_rows.cpu().tolist()))
            return decode(blocks, prompt_length, active_rows, suffix_length)

        def trace_reorder(parent_indices: torch.Tensor, active_rows: torch.Tensor) -> None:
            self.parent_trace.append(parent_indices.cpu().tolist())
            reorder(parent_indices, active_rows)

        def fail_one_prefill(*args: Any, **kwargs: Any) -> torch.Tensor:
            logits = prefill(*args, **kwargs)
            if self.failed_roots:
                logits[:, self.failed_roots] = float("-inf")
                self.failed_roots = []
            return logits

        def fail_second_decode(owner: Any) -> torch.Tensor:
            logits = decode_logits(owner)
            if owner.last_stage.decode_step == 1 and self.failed_terminal_tokens:
                logits[:, self.failed_terminal_tokens] = float("-inf")
                self.failed_terminal_tokens = []
            return logits

        pool.decode = trace_decode
        pool.reorder = trace_reorder
        runner._prefill_logits = fail_one_prefill
        runner._decode_logits = fail_second_decode

    def fail_next_beam_prefill(self, roots: list[int]) -> None:
        self.failed_roots = roots

    def fail_next_beam_second_decode(self, terminal_tokens: list[int]) -> None:
        self.failed_terminal_tokens = terminal_tokens

    def read_private_kv_trace(self) -> tuple[list[int], list[list[int]]]:
        trace = self.active_counts, self.parent_trace
        self.active_counts, self.parent_trace = [], []
        return trace


@dataclass(frozen=True)
class _NativeReference:
    ranked: list[tuple[tuple[int, ...], float]]
    active_counts: list[int]
    decode_parents: list[int]


def _native_full_prefix_references(
    options: dict[str, Any], prompts: tuple[list[int], ...], paths: list[tuple[int, ...]]
) -> list[_NativeReference]:
    from vllm import LLM, SamplingParams

    from vllm_gr.entrypoints.common.lifecycle import shutdown_sync_engine

    children: dict[tuple[int, ...], set[int]] = defaultdict(set)
    for path in paths:
        for depth, token in enumerate(path):
            children[path[:depth]].add(token)

    engine = LLM(**options)
    references = []
    try:
        for prompt in prompts:
            ranked: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
            active_counts: list[int] = []
            decode_parents: list[int] = []
            for step in range(3):
                if step:
                    active_counts.append(len(ranked))
                expanded: list[tuple[int, tuple[int, ...], float]] = []
                for parent, (prefix, score) in enumerate(ranked):
                    tokens = sorted(children[prefix])
                    params = SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=tokens)
                    (request,) = engine.generate(
                        [{"prompt_token_ids": [*prompt, *prefix]}], params, use_tqdm=False
                    )
                    logprobs = request.outputs[0].logprobs
                    assert logprobs is not None
                    (row,) = logprobs
                    expanded.extend(
                        (parent, (*prefix, token), score + row[token].logprob) for token in tokens
                    )
                selected = sorted(expanded, key=lambda entry: (-entry[2], entry[0], entry[1][-1]))[
                    :4
                ]
                if step == 1:
                    # Intermediate Decode rows are grouped by parent, not
                    # terminal score. The rank within each group is stable.
                    selected.sort(key=lambda entry: entry[0])
                    decode_parents = [parent for parent, _, _ in selected]
                ranked = [(path, score) for _, path, score in selected]
            references.append(_NativeReference(ranked, active_counts, decode_parents))
    finally:
        shutdown_sync_engine(engine.llm_engine)
    return references


def _submit_prepared(client: BeamSearchClient, request: BeamBatchRequest) -> BeamBatchResult:
    session = client.submit_once(request)
    try:
        return client.wait_final(session)
    finally:
        client.close(session)


def test_mlu_two_decodes_rank_repeated_parents_and_recover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    snapshot = os.environ.get("VLLM_GR_TEST_MODEL")
    if not snapshot:
        pytest.skip(f"set VLLM_GR_TEST_MODEL to OneRec-1.7B at {_ONEREC_REVISION}")
    assert snapshot is not None
    pytest.importorskip("torch_mlu")
    pytest.importorskip("vllm_mlu")
    import torch
    from msgspec.structs import replace as replace_struct
    from transformers import AutoTokenizer
    from vllm.sampling_params import StructuredOutputsParams

    if not torch.mlu.is_available():
        pytest.skip("no MLU device is visible")

    from vllm_gr.constraints.artifact_builder import build_single_trie_artifact
    from vllm_gr.entrypoints.beam_search.client import BeamSearchClient
    from vllm_gr.entrypoints.beam_search.protocol import OfflineBeamSearchRequest
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.beam.batch_contracts import ADMISSION_REJECTED_CODE

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    model = Path(snapshot).resolve()
    assert (model / "config.json").is_file(), model
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompt = tokenizer.encode(_PROMPT * 5, add_special_tokens=False)[:62]
    recovery_prompt = prompt[:-3]
    begin_id = tokenizer.convert_tokens_to_ids(_BEGIN)
    native_prompt = [*prompt, begin_id]
    native_recovery_prompt = [*recovery_prompt, begin_id]
    assert len(native_prompt) == 63 and len(native_prompt) % 16 == 15
    triples = [dict(zip("abc", (f"<s_{s}_{n}>" for s, n in zip("abc", row)))) for row in _TRIPLES]
    paths = [tuple(tokenizer.convert_tokens_to_ids(list(row.values()))) for row in triples]
    roots = sorted({path[0] for path in paths})
    assert len(roots) == 3
    options: dict[str, Any] = {
        "model": str(model),
        "tokenizer": str(model),
        "dtype": "bfloat16",
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": False,
        "max_model_len": 128,
        "max_num_seqs": 4,
        "max_logprobs": 4,
        "block_size": 16,
        "kv_cache_memory_bytes": 256 * 1024**2,
        "disable_log_stats": True,
        "seed": 0,
    }
    reference, recovery_reference = _native_full_prefix_references(
        options, (native_prompt, native_recovery_prompt), paths
    )
    assert reference.decode_parents == [0, 0, 2, 2], (
        f"native parents do not match the OneRec fixture at {_ONEREC_REVISION}",
        reference.decode_parents,
    )
    catalog = tmp_path / "catalog.json"
    artifact = tmp_path / "catalog.safetensors"
    catalog.write_text(json.dumps({"triples": triples}), encoding="utf-8")
    artifact_digest, tokenizer_digest = build_single_trie_artifact(model, catalog, artifact)
    config = {
        "worker_decision": True,
        "beam_graph_enabled": False,
        "prefill_graph_enabled": False,
        "head_slice": 0,
        "beam_width": [4, 4, 4],
        "candidate_width": [4, 4, 4],
        "max_decode_steps": 3,
        "beam_batch_sizes": [1],
        "constraint_mode": "table",
        "constraint_table": {
            "backend": "platform",
            "format": "constraint_table_v1",
            "path": str(artifact),
            "max_top_k": 4,
            "digests": {"artifact": artifact_digest, "tokenizer": tokenizer_digest},
        },
    }
    beam_options = {
        **options,
        "attention_config": {"backend": "CUSTOM"},
        "async_scheduling": True,
        "worker_extension_cls": f"{__name__}.BeamReorderExtension",
    }
    with GRLLM(**beam_options, gr=config) as engine:
        from vllm_gr.v1.core.sched.mlu_scheduler import MLUGRAsyncScheduler

        scheduler = engine.llm_engine.vllm_config.scheduler_config
        assert scheduler.get_scheduler_cls() is MLUGRAsyncScheduler
        engine.collective_rpc("observe_private_kv")
        params = BeamSearchParams(
            beam_width=4,
            max_tokens=5,
            begin_token=_BEGIN,
            end_token=_END,
            temperature=0.0,
            ignore_eos=True,
        )
        call = OfflineBeamSearchRequest([{"prompt_token_ids": prompt}], params)
        client = BeamSearchClient(engine)
        request = client.prepare_request(call)
        assert request.output_options.num_return_sequences == 4
        sampling = request.items[0].request.sampling_params
        assert sampling is not None
        sampling.structured_outputs = StructuredOutputsParams(choice=["yes", "no"])
        rejected = _submit_prepared(client, request)
        assert rejected.output is None and rejected.failure is not None
        assert rejected.failure.code == ADMISSION_REJECTED_CODE
        assert "does not support native structured outputs" in rejected.failure.message

        def check_success(call: OfflineBeamSearchRequest, target: _NativeReference) -> float:
            result = _submit_prepared(client, client.prepare_request(call))
            assert result.output is not None and result.failure is None
            (item,) = result.output.items
            assert [beam.token_ids for beam in item.sequences] == [
                path for path, _ in target.ranked
            ]
            expected = [score for _, score in target.ranked]
            observed: list[float | None] = [beam.cumulative_logprob for beam in item.sequences]
            assert observed == pytest.approx(expected, abs=_SCORE_ABS_TOL)
            ((active_counts, parents),) = engine.collective_rpc("read_private_kv_trace")
            assert active_counts == target.active_counts
            assert parents == [target.decode_parents]
            return max(
                abs(actual - score)
                for actual, score in zip(observed, expected, strict=True)
                if actual is not None
            )

        def check_failure() -> None:
            failed = _submit_prepared(client, client.prepare_request(call))
            assert failed.output is None and failed.failure is not None
            assert failed.failure.code == "no_valid_beams"

        deltas = [check_success(call, reference)]
        compact_params = replace_struct(params, result_width=2)
        compact_call = OfflineBeamSearchRequest([{"prompt_token_ids": prompt}], compact_params)
        compact_request = client.prepare_request(compact_call)
        assert compact_request.output_options.num_return_sequences == 2
        compact_reference = replace(reference, ranked=reference.ranked[:2])
        deltas.append(check_success(compact_call, compact_reference))
        engine.collective_rpc("fail_next_beam_prefill", args=(roots,))
        check_failure()
        ((active_counts, parents),) = engine.collective_rpc("read_private_kv_trace")
        assert not active_counts and not parents
        deltas.append(check_success(call, reference))

        # Fail only after the real second Decode has consumed the reordered KV.
        terminal_tokens = sorted({path[-1] for path in paths})
        engine.collective_rpc("fail_next_beam_second_decode", args=(terminal_tokens,))
        check_failure()
        ((active_counts, parents),) = engine.collective_rpc("read_private_kv_trace")
        assert active_counts == reference.active_counts
        assert parents == [reference.decode_parents]
        recovery = OfflineBeamSearchRequest([{"prompt_token_ids": recovery_prompt}], params)
        deltas.append(check_success(recovery, recovery_reference))
        record_property("max_abs_cumulative_logprob_delta", max(deltas))
