# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the captured MLU scoring and Prefill shape boundaries."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.mlu_test, pytest.mark.l2]


@pytest.fixture
def mlu_device() -> torch.device:
    pytest.importorskip("torch_mlu")
    pytest.importorskip("vllm_mlu")
    if not torch.mlu.is_available():
        pytest.skip("no MLU device is visible")
    return torch.device("mlu", torch.mlu.current_device())


@torch.inference_mode()
def test_ragged_suffix_replay_reads_current_inputs_and_masks(mlu_device, monkeypatch):
    from vllm_gr.v1.attention.backends.beam_attn_mlu import (
        _ACTIVE_DECODE,
        _activate_decode,
        _RaggedPackedSuffixContext,
    )
    from vllm_gr.v1.worker.mlu import decode_graph

    monkeypatch.setattr(
        decode_graph, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    )
    ids = torch.arange(8, dtype=torch.int32, device=mlu_device)
    positions = torch.arange(8, dtype=torch.int32, device=mlu_device)
    active = torch.ones(8, dtype=torch.bool, device=mlu_device)
    offsets = torch.arange(9, dtype=torch.int32, device=mlu_device)
    frame = _RaggedPackedSuffixContext(
        {},
        torch.zeros(8, device=mlu_device),
        offsets,
        offsets,
        active,
        ((0, 4, 4), (1, 5, 4)),
        1,
        None,
    )

    def forward(*, input_ids, positions):
        mask = _ACTIVE_DECODE.get().active_rows
        return torch.where(mask, input_ids + positions, 0)

    graph = decode_graph.MLUBeamDecodeGraph(mlu_device, forward)
    try:
        with _activate_decode(frame):
            first = graph.run_scoring("ragged", forward, ids, positions)
            torch.testing.assert_close(first, ids * 2)

        ids.add_(10)
        positions.add_(2)
        active[3:6] = False
        with _activate_decode(frame):
            second = graph.run_scoring("ragged", forward, ids, positions)
            torch.testing.assert_close(second, torch.where(active, ids + positions, 0))
        assert graph.status()["scoring"] == {"entries": 1, "captures": 1, "replays": 2}
    finally:
        graph.close()
    assert graph.status()["scoring"]["entries"] == 0


@torch.inference_mode()
def test_prefill_graph_separates_batch_sizes_at_equal_max_lengths(mlu_device, monkeypatch):
    from vllm_mlu.v1.attention.backends.tmo_flash_attn import TMOChunkFlashAttentionMetadata

    from vllm_gr.v1.worker.mlu import prefill_graph

    @dataclass
    class AttentionMetadata:
        max_seq_len: int
        max_query_len: int
        infer_mode: str
        query_start_loc: torch.Tensor
        num_actual_tokens: int
        chunk_fa_metadata: TMOChunkFlashAttentionMetadata

    @dataclass
    class CommonMetadata:
        req_idx: np.ndarray
        seq_lens_cpu_upper_bound: np.ndarray

    context = SimpleNamespace(attn_metadata={}, slot_mapping={})
    monkeypatch.setattr(prefill_graph, "get_forward_context", lambda: context)
    monkeypatch.setattr(prefill_graph, "TMOFlashAttentionMetadata", AttentionMetadata)
    monkeypatch.setattr(prefill_graph, "MLUCommonAttentionMetadata", CommonMetadata)
    graph = prefill_graph.MLUBeamPrefillGraph(mlu_device)

    def forward(*, input_ids):
        chunk = context.attn_metadata["layer"].chunk_fa_metadata.prefill_ctx
        return input_ids + chunk.cu_seqlens_q[-1] + chunk.cu_seqlens_kv[-1]

    candidates = {}
    for size in (2, 4):
        offsets = torch.arange(0, 8 * (size + 1), 8, device=mlu_device)
        ids = torch.arange(8 * size, device=mlu_device)
        candidates[size] = offsets, ids
    try:
        for step, size in enumerate((2, 4, 2, 4)):
            offsets, ids = candidates[size]
            create_chunk = TMOChunkFlashAttentionMetadata.ChunkContextMetadata
            chunk = TMOChunkFlashAttentionMetadata(
                prefill_ctx=create_chunk(
                    size, ids.numel(), offsets + step, offsets - step * 2, 8, 8
                ),
                decode_ctx=create_chunk(0, 0, offsets[:1], offsets[:1], 0, 0),
            )
            metadata = AttentionMetadata(8, 8, "chunked", offsets, ids.numel(), chunk)
            common = CommonMetadata(np.arange(size) + step, np.full(size, 8))
            context.attn_metadata = {"layer": metadata, "common_metadata": common}
            ids.add_(1)
            output = graph._run(forward, {"input_ids": ids})
            torch.testing.assert_close(output, ids + 2 * ids.numel() - step)
        assert graph.status()["replayed"] == {"8:8:chunked:2:16": 2, "8:8:chunked:4:32": 2}
        assert graph.status()["fallback"] == {}

        variant_bounds = common.seq_lens_cpu_upper_bound.copy()
        variant_bounds[0] += 1
        context.attn_metadata["common_metadata"] = CommonMetadata(common.req_idx, variant_bounds)
        output = graph._run(forward, {"input_ids": ids})
        torch.testing.assert_close(output, ids + 2 * ids.numel() - step)
        assert graph.status()["replays"] == 4
        assert graph.status()["fallback"] == {"changed_metadata": 1}

        # A recurring layout can join the existing capture at this shape.
        output = graph._run(forward, {"input_ids": ids})
        torch.testing.assert_close(output, ids + 2 * ids.numel() - step)
        assert graph.status()["variants"]["8:8:chunked:4:32"] == 2

        context.attn_metadata["common_metadata"] = common
        output = graph._run(forward, {"input_ids": ids})
        torch.testing.assert_close(output, ids + 2 * ids.numel() - step)
        assert graph.status()["replays"] == 6
        assert graph.status()["captures"] == 3
    finally:
        graph.close()


@torch.inference_mode()
def test_long_native_scoring_replays_fresh_input_ids_at_exact_shape(mlu_device, monkeypatch):
    from vllm_gr.v1.worker.mlu import decode_graph, prefill_graph

    @dataclass
    class AttentionMetadata:
        max_seq_len: int
        max_query_len: int
        infer_mode: str
        query_start_loc: torch.Tensor
        num_actual_tokens: int
        chunk_fa_metadata: None = None

    monkeypatch.setattr(prefill_graph, "TMOFlashAttentionMetadata", AttentionMetadata)
    length = 513
    positions = torch.arange(length, dtype=torch.int32, device=mlu_device)
    offsets = torch.tensor([0, length], device=mlu_device)
    attention = {"layer": AttentionMetadata(length, length, "cold", offsets, length)}
    context = SimpleNamespace(attn_metadata=attention, slot_mapping={})
    monkeypatch.setattr(prefill_graph, "get_forward_context", lambda: context)

    def forward(*, input_ids, positions):
        return input_ids + positions

    graph = decode_graph.MLUBeamDecodeGraph(mlu_device, forward)
    try:
        ids = torch.empty_like(positions)
        for value in (10, 20, 30):
            ids.fill_(value)
            hidden = graph.run_native_scoring(forward, ids, positions)
            torch.testing.assert_close(hidden, positions + ids)

        stats = graph.status()["native_scoring"]
        assert stats["captured"] == [[length, length, "cold"]]
        assert stats["fallback"] == {"capture_warmup": 1}
        assert (stats["captures"], stats["replays"]) == (1, 2)
    finally:
        graph.close()


@torch.inference_mode()
def test_decode_variant_does_not_evict_warm_graph_in_one_generation(mlu_device, monkeypatch):
    from vllm_gr.v1.attention.backends.beam_attn_mlu import (
        _activate_decode,
        _RaggedPackedSuffixContext,
    )
    from vllm_gr.v1.worker.mlu import decode_graph

    monkeypatch.setattr(decode_graph, "_MAX_SCORING_SHAPES", 1)
    monkeypatch.setattr(
        decode_graph, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    )
    ids = torch.arange(8, dtype=torch.int32, device=mlu_device)
    offsets = torch.arange(9, dtype=torch.int32, device=mlu_device)
    frame = _RaggedPackedSuffixContext(
        {},
        torch.zeros(8, device=mlu_device),
        offsets,
        offsets,
        torch.ones(8, dtype=torch.bool, device=mlu_device),
        ((0, 4, 4), (1, 5, 4)),
        1,
        None,
    )

    def forward(*, input_ids, positions):
        return input_ids + positions

    graph = decode_graph.MLUBeamDecodeGraph(mlu_device, forward)
    try:
        with _activate_decode(frame):
            graph.run_scoring("common", forward, ids, ids, generation=1)
            for _ in range(2):
                result = graph.run_scoring("uncommon", forward, ids, ids, generation=2)
                torch.testing.assert_close(result, ids * 2)
            graph.run_scoring("common", forward, ids, ids, generation=2)
            assert graph.status()["evictions"] == 0
            assert graph.status()["fallback"] == {"scoring_variant_warmup": 2}
            graph.run_scoring("uncommon", forward, ids, ids, generation=3)
            assert graph.status()["evictions"] == 1
    finally:
        graph.close()
