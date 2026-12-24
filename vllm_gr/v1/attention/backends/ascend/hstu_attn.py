# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend HSTU backend using ops_rec and a self-contained metadata builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder

from vllm_gr.v1.attention.backends.hstu_attn import (
    HSTUAttentionBackend,
    HSTUAttentionImpl,
    HSTUAttentionMetadata,
    HSTUAttentionMetadataBuilderMixin,
)

HSTU_ATTN_OP = "vllm_gr::hstu_attn_forward"


@dataclass
class HSTURankingAttentionMetadata:
    """Minimal metadata the HSTU ranking path reads."""

    query_start_loc: Any = None
    additional_metadata: dict[str, Any] = field(default_factory=dict)


def _probe_unavailable_reason() -> str | None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return "torch-npu is not installed"
    except OSError as error:
        return f"torch-npu is unavailable: {error}"
    try:
        # Importing ops_rec registers hstu_forward_v2 and the vendor attention
        # kernels in torch.ops.ops_rec.
        import ops_rec  # noqa: F401
    except (ImportError, OSError) as error:
        return f"ops_rec is unavailable: {error}"
    try:
        getattr(torch.ops.ops_rec, "hstu_forward_v2")
    except Exception:
        return "torch.ops.ops_rec.hstu_forward_v2 is unavailable"
    return None


# Resolved once: the kernels are registered at import and never withdrawn, so
# re-probing every forward would only add an import and a getattr to the path.
_UNAVAILABLE_REASON = _probe_unavailable_reason()


def _hstu_forward_v2(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    seq_offset: torch.Tensor,
    num_targets: torch.Tensor,
    max_seq_len: int,
    scale: float,
    alpha: float,
) -> torch.Tensor:
    reason = _UNAVAILABLE_REASON
    if reason is not None:
        raise RuntimeError(f"Ascend HSTU attention is unavailable: {reason}")
    seq_offset_q = seq_offset.to(torch.int32)
    return torch.ops.ops_rec.hstu_forward_v2(
        q=query.contiguous(),
        k=key.contiguous(),
        v=value.contiguous(),
        max_seqlen_q=max_seq_len,
        max_seqlen_k=max_seq_len,
        seq_offset_q=seq_offset_q,
        seq_offset_k=seq_offset_q,
        rab=None,
        num_context=None,
        num_target=num_targets,
        scale=scale,
        target_group_size=1,
        alpha=alpha,
        window_size_left=-1,
        window_size_right=0,
        metadata=None,
        sparse_info=None,
        deterministic=True,
        bitmap_format=0,
    )


if not hasattr(torch.ops.vllm_gr, "hstu_attn_forward"):

    @torch.library.custom_op(HSTU_ATTN_OP, mutates_args=())
    def _hstu_attn_forward_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        alpha: float,
        num_contexts: torch.Tensor | None,
        num_targets: torch.Tensor | None,
    ) -> torch.Tensor:
        """HSTU attention as a traced black box.

        The kernel is a pybind call into ops_rec. Without this wrapper the
        compiler sees an opaque Python call and falls back to eager as soon as
        the token axis is dynamic.
        """
        del cu_seqlens_k, max_seqlen_k, num_contexts
        return _hstu_forward_v2(
            query,
            key,
            value,
            seq_offset=cu_seqlens_q,
            num_targets=num_targets,
            max_seq_len=max_seqlen_q,
            scale=1.0 / max_seqlen_q,
            alpha=alpha,
        ).view(-1, query.shape[1], query.shape[2])

    @_hstu_attn_forward_op.register_fake
    def _hstu_attn_forward_fake(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        alpha: float,
        num_contexts: torch.Tensor | None,
        num_targets: torch.Tensor | None,
    ) -> torch.Tensor:
        del key, value, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
        del alpha, num_contexts, num_targets
        # Attention preserves the query layout: (total_q, num_heads, head_dim).
        # Declaring the shape here keeps the compiler from deriving the token
        # count through the varlen branch.
        return torch.empty_like(query)

else:
    _hstu_attn_forward_op = torch.ops.vllm_gr.hstu_attn_forward


class AscendHSTUAttentionMetadataBuilder(
    HSTUAttentionMetadataBuilderMixin, AttentionMetadataBuilder
):
    """Builds the metadata container the HSTU path attaches its state to.

    The HSTU model builds and attaches its own attention metadata during the
    forward pass, so this builder only has to hand back an object exposing
    query_start_loc and additional_metadata.
    """

    _cudagraph_support = AttentionCGSupport.NEVER

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        del common_prefix_len, fast_build
        return HSTURankingAttentionMetadata(query_start_loc=common_attn_metadata.query_start_loc)


class AscendHSTUAttentionImpl(HSTUAttentionImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.num_heads < 2 or self.num_heads > 8 or self.num_heads % 2:
            raise ValueError("Ascend HSTU requires an even local head count in [2, 8]")

    def _forward_hstu_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        state: HSTUAttentionMetadata,
    ) -> torch.Tensor:
        if state.max_num_targets > 512:
            raise ValueError("Ascend HSTU requires candidate_num <= 512")
        return _hstu_attn_forward_op(
            query,
            key,
            value,
            state.cu_seqlens_q,
            state.cu_seqlens_q,
            state.max_seq_len,
            state.max_seq_len,
            self.scale,
            None,
            state.num_targets,
        )


class AscendHSTUAttentionBackend(HSTUAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return AscendHSTUAttentionImpl

    @staticmethod
    def get_builder_cls():
        return AscendHSTUAttentionMetadataBuilder

    @classmethod
    def get_supported_kernel_block_sizes(cls, kv_cache_spec=None) -> list[int]:
        del kv_cache_spec
        return [128]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        del default_block_size
        return 128

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "",
    ) -> tuple[int, ...]:
        del cache_dtype_str
        return (2, num_blocks, block_size, num_kv_heads, head_size)
