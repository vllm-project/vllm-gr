# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Unit tests for Qwen3.5 GDN Prefill FULL CUDA Graph metadata staging."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_gr.v1.forward_context import fresh_prefill_capture
from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
    _uninstall_gdn_prefill_graph_staging,
    _wrap_gdn_builder_for_prefill_graph,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@dataclass
class _FakeGDNMeta:
    num_prefills: int
    num_decodes: int
    num_spec_decodes: int
    prefill_query_start_loc: torch.Tensor
    non_spec_query_start_loc: torch.Tensor
    prefill_state_indices: torch.Tensor
    non_spec_state_indices_tensor: torch.Tensor
    prefill_has_initial_state: torch.Tensor
    has_initial_state: torch.Tensor
    nums_dict: dict[int, dict[str, Any]]
    batch_ptr: torch.Tensor
    token_chunk_offset_ptr: torch.Tensor


class _FakeCommonMeta:
    def __init__(self, num_reqs: int, is_prefilling: torch.Tensor | None = None) -> None:
        self.num_reqs = num_reqs
        self.is_prefilling = is_prefilling

    def replace(self, **kwargs: Any) -> _FakeCommonMeta:
        return _FakeCommonMeta(
            num_reqs=kwargs.get("num_reqs", self.num_reqs),
            is_prefilling=kwargs.get("is_prefilling", self.is_prefilling),
        )


class _FakeGDNBuilder:
    def __init__(self) -> None:
        self.capture_calls: list[Any] = []
        self.build_calls: list[Any] = []

    def build(self, common_prefix_len: int, common: Any, *args: Any) -> _FakeGDNMeta:
        self.build_calls.append((common_prefix_len, common, args))
        n = common.num_reqs
        q = torch.arange(0, (n + 1) * 16, 16, dtype=torch.int32)
        s = torch.arange(1, n + 1, dtype=torch.int32)
        h = torch.zeros(n, dtype=torch.bool)
        mlist_len = 2 * n
        bp = torch.arange(mlist_len, dtype=torch.int32)
        tco = torch.arange(10, 10 + mlist_len, dtype=torch.int32)
        nums = {8: {"mlist_len": mlist_len, "batch_ptr": bp, "token_chunk_offset_ptr": tco}}
        return _FakeGDNMeta(
            num_prefills=n,
            num_decodes=0,
            num_spec_decodes=0,
            prefill_query_start_loc=q,
            non_spec_query_start_loc=q,
            prefill_state_indices=s,
            non_spec_state_indices_tensor=s,
            prefill_has_initial_state=h,
            has_initial_state=h,
            nums_dict=nums,
            batch_ptr=bp,
            token_chunk_offset_ptr=tco,
        )

    def build_for_cudagraph_capture(self, common: Any) -> str:
        self.capture_calls.append(common)
        return "native_capture"

    def update_block_table(
        self, metadata: _FakeGDNMeta, blk_table: torch.Tensor, slot_mapping: torch.Tensor
    ) -> _FakeGDNMeta:
        new_s = blk_table[: metadata.num_prefills, 0].clone()
        return _FakeGDNMeta(
            **{
                **metadata.__dict__,
                "prefill_state_indices": new_s,
                "non_spec_state_indices_tensor": new_s,
            }
        )


def test_gdn_prefill_staging_reuses_addresses_and_clears_trailing_conv_slots() -> None:
    builder = _FakeGDNBuilder()
    _wrap_gdn_builder_for_prefill_graph(builder, torch.device("cpu"), max_reqs=4, max_tokens=512)

    m4 = builder.build(0, _FakeCommonMeta(4))
    m1 = builder.build(0, _FakeCommonMeta(1))

    # Fixed addresses preserved across calls.
    assert m4.prefill_query_start_loc.data_ptr() == m1.prefill_query_start_loc.data_ptr()
    assert m4.non_spec_query_start_loc.data_ptr() == m1.prefill_query_start_loc.data_ptr()
    assert m4.prefill_state_indices.data_ptr() == m1.prefill_state_indices.data_ptr()
    assert m4.batch_ptr.data_ptr() == m1.batch_ptr.data_ptr()
    assert m4.token_chunk_offset_ptr.data_ptr() == m1.token_chunk_offset_ptr.data_ptr()

    # Trailing conv chunk slots from previous longer batch are reset to PAD_SLOT_ID (-1).
    assert m1.batch_ptr[:2].tolist() == [0, 1]
    assert m1.batch_ptr[2:8].tolist() == [-1] * 6
    assert m1.token_chunk_offset_ptr[2:8].tolist() == [-1] * 6

    # update_block_table stages new state indices into the same fixed buffer.
    blk = torch.tensor([[99], [88]], dtype=torch.int32)
    m1_updated = builder.update_block_table(m1, blk, torch.empty(0))
    assert m1_updated.prefill_state_indices.data_ptr() == m1.prefill_state_indices.data_ptr()
    assert m1_updated.non_spec_state_indices_tensor.tolist() == [99]


def test_gdn_prefill_staging_isolates_multiple_builders_and_restores_on_uninstall() -> None:
    b0, b1 = _FakeGDNBuilder(), _FakeGDNBuilder()
    orig0 = (b0.build, b0.build_for_cudagraph_capture, b0.update_block_table)
    _wrap_gdn_builder_for_prefill_graph(b0, torch.device("cpu"), max_reqs=4, max_tokens=256)
    _wrap_gdn_builder_for_prefill_graph(b1, torch.device("cpu"), max_reqs=4, max_tokens=256)

    m0 = b0.build(0, _FakeCommonMeta(2))
    m1 = b1.build(0, _FakeCommonMeta(2))
    assert m0.prefill_state_indices.data_ptr() != m1.prefill_state_indices.data_ptr()
    assert m0.batch_ptr.data_ptr() != m1.batch_ptr.data_ptr()

    # Capture bypass activates only inside fresh_prefill_capture().
    assert b0.build_for_cudagraph_capture(_FakeCommonMeta(2)) == "native_capture"
    with fresh_prefill_capture():
        captured = b0.build_for_cudagraph_capture(_FakeCommonMeta(2))
        assert isinstance(captured, _FakeGDNMeta)
        assert captured.prefill_query_start_loc.data_ptr() == m0.prefill_query_start_loc.data_ptr()

    runner = SimpleNamespace(attn_groups=[[SimpleNamespace(get_metadata_builder=lambda b=b0: b)]])
    _uninstall_gdn_prefill_graph_staging(runner)
    assert (b0.build, b0.build_for_cudagraph_capture, b0.update_block_table) == orig0
    assert not b0._gr_prefill_gdn_staged
