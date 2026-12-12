# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare Cambricon eager Beam with scores from native full prefixes."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import torch

    from vllm_gr.entrypoints.beam_search.client import BeamSearchClient
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest, BeamBatchResult

pytestmark = [pytest.mark.l2, pytest.mark.mlu_test, pytest.mark.model_test]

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
    """Observe the production reorder and inject one no-candidate Prefill."""

    def observe_private_kv(self) -> None:
        worker: Any = getattr(self, "worker", self)
        runner = worker.model_runner
        pool = runner._gr_attention_execution
        decode: Callable[[torch.Tensor, int, torch.Tensor, int], AbstractContextManager[None]] = (
            pool.decode
        )
        reorder = pool.reorder
        prefill: Callable[..., torch.Tensor] = runner._prefill_logits
        self.active_counts: list[int] = []
        self.parent_trace: list[list[int]] = []
        self.failed_roots: list[int] = []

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

        pool.decode = trace_decode
        pool.reorder = trace_reorder
        runner._prefill_logits = fail_one_prefill

    def fail_next_beam_prefill(self, roots: list[int]) -> None:
        self.failed_roots = roots

    def read_private_kv_trace(self) -> tuple[list[int], list[list[int]]]:
        trace = self.active_counts, self.parent_trace
        self.active_counts, self.parent_trace = [], []
        return trace


def _native_full_prefix_reference(
    options: dict[str, Any], prompt: list[int], paths: list[tuple[int, ...]]
) -> list[tuple[tuple[int, ...], float]]:
    from vllm import LLM, SamplingParams

    from vllm_gr.entrypoints.common.lifecycle import shutdown_sync_engine

    children: dict[tuple[int, ...], set[int]] = defaultdict(set)
    for path in paths:
        for depth, token in enumerate(path):
            children[path[:depth]].add(token)

    engine = LLM(**options)
    ranked: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
    try:
        for _ in range(3):
            expanded: list[tuple[tuple[int, ...], float]] = []
            for prefix, score in ranked:
                tokens = sorted(children[prefix])
                params = SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=tokens)
                (request,) = engine.generate(
                    [{"prompt_token_ids": [*prompt, *prefix]}], params, use_tqdm=False
                )
                logprobs = request.outputs[0].logprobs
                assert logprobs is not None
                (row,) = logprobs
                expanded.extend(((*prefix, token), score + row[token].logprob) for token in tokens)
            ranked = sorted(expanded, key=lambda entry: (-entry[1], entry[0]))[:4]
    finally:
        shutdown_sync_engine(engine.llm_engine)
    return ranked


def _submit_prepared(client: BeamSearchClient, request: BeamBatchRequest) -> BeamBatchResult:
    session = client.submit_once(request)
    try:
        return client.wait_final(session)
    finally:
        client.close(session)


def test_mlu_two_decodes_rank_repeated_parents_and_recover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = os.environ.get("VLLM_GR_TEST_MODEL")
    if not snapshot:
        pytest.skip("set VLLM_GR_TEST_MODEL to a local OneRec-1.7B snapshot")
    assert snapshot is not None
    pytest.importorskip("torch_mlu")
    pytest.importorskip("vllm_mlu")
    import torch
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
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    model = Path(snapshot).resolve()
    assert (model / "config.json").is_file(), model
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompt = tokenizer.encode(_PROMPT * 5, add_special_tokens=False)[:62]
    native_prompt = [*prompt, tokenizer.convert_tokens_to_ids(_BEGIN)]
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
    reference = _native_full_prefix_reference(options, native_prompt, paths)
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
    with GRLLM(
        **options,
        attention_config={"backend": "CUSTOM"},
        async_scheduling=True,
        gr=config,
        worker_extension_cls=f"{__name__}.BeamReorderExtension",
    ) as engine:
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
        sampling = request.items[0].request.sampling_params
        assert sampling is not None
        sampling.structured_outputs = StructuredOutputsParams(choice=["yes", "no"])
        rejected = _submit_prepared(client, request)
        assert rejected.output is None and rejected.failure is not None
        assert rejected.failure.code == ADMISSION_REJECTED_CODE
        assert "does not support native structured outputs" in rejected.failure.message

        # Check recovery separately after a refusal and a Worker Prefill failure.
        for inject_failure in (False, True):
            if inject_failure:
                engine.collective_rpc("fail_next_beam_prefill", args=(roots,))
                failed = _submit_prepared(client, client.prepare_request(call))
                assert failed.output is None and failed.failure is not None
                assert failed.failure.code == "no_valid_beams"
                ((active_counts, parents),) = engine.collective_rpc("read_private_kv_trace")
                assert not active_counts and not parents

            result = _submit_prepared(client, client.prepare_request(call))
            assert result.output is not None and result.failure is None
            (item,) = result.output.items
            assert [beam.token_ids for beam in item.sequences] == [path for path, _ in reference]
            assert [beam.cumulative_logprob for beam in item.sequences] == pytest.approx(
                [score for _, score in reference], abs=0.2
            )
            ((active_counts, parents),) = engine.collective_rpc("read_private_kv_trace")
            assert active_counts == [3, 4]
            assert parents == [[0, 0, 2, 2]]
