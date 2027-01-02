# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Attention metadata and causal masks for native Prefill and Decode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.v1.attention.backend import (
    AttentionMetadata,
    AttentionMetadataBuilder,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import KVCacheSpec

    from ..graph.prefill import PrefillGraph


@dataclass
class AscendAttentionMetadata(AttentionMetadata):
    query_start_loc: tuple[int, ...]
    seq_lens: tuple[int, ...]
    block_table: torch.Tensor | None
    slot_mapping: torch.Tensor | None
    causal_mask: torch.Tensor | None = None
    graph_prefill: PrefillGraph | None = None
    fresh_disjoint: bool = False
    profile_kv: torch.Tensor | None = None


@dataclass
class BeamDecodeMetadata(AttentionMetadata):
    block_table: torch.Tensor
    prefix_lens: torch.Tensor
    suffix_caches: dict[str, tuple[torch.Tensor, torch.Tensor]]
    decode_step: int
    slot_mapping: None = None
    step_tensor: torch.Tensor | None = None
    beam_slots: torch.Tensor | None = None
    profile_kv: torch.Tensor | None = None


def create_causal_mask(device: torch.device) -> torch.Tensor:
    # FIA's right-down causal mode consumes the compressed 2048-square mask,
    # including contexts longer than 2048 and Prefix Cache suffix queries.
    return torch.ones((2048, 2048), dtype=torch.int8, device=device).triu_(1)


class AscendMetadataBuilder(AttentionMetadataBuilder[AscendAttentionMetadata]):
    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendAttentionMetadata:
        raise NotImplementedError(
            "Native Ascend attention uses build_native with exact host lengths"
        )

    @staticmethod
    def build_native(
        query_start_loc: tuple[int, ...],
        seq_lens: tuple[int, ...],
        block_table: torch.Tensor | None,
        slot_mapping: torch.Tensor | None,
        causal_mask: torch.Tensor,
        *,
        graph_prefill: PrefillGraph | None = None,
    ) -> AscendAttentionMetadata:
        """Build from the native Runner's host lengths and device buffers."""
        return AscendAttentionMetadata(
            query_start_loc,
            seq_lens,
            block_table,
            slot_mapping,
            causal_mask,
            graph_prefill=graph_prefill,
        )
