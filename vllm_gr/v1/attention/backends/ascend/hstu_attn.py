# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Ascend HSTU backend using ops_rec and native Ascend metadata."""

from __future__ import annotations

# Importing ops_rec registers hstu_forward_v2 in torch.ops.ops_rec.
import ops_rec  # noqa: E402, F401
import torch
from vllm.v1.attention.backend import AttentionCGSupport
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionMetadataBuilder,
)

from vllm_gr.v1.attention.backends.hstu_attn import (
    HSTUAttentionBackend,
    HSTUAttentionImpl,
    HSTUAttentionMetadata,
    HSTUAttentionMetadataBuilderMixin,
)


def _unavailable_reason() -> str | None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return "torch-npu is not installed"
    try:
        from vllm_ascend.utils import get_ascend_device_type
    except ImportError:
        return "vllm-ascend HSTU device detection is unavailable"
    device_type = get_ascend_device_type()
    if "a5" not in str(getattr(device_type, "name", device_type)).lower():
        return "the 0.23 HSTU integration is validated only on Ascend A5"
    try:
        getattr(torch.ops.ops_rec, "hstu_forward_v2")
    except Exception:
        return "torch.ops.ops_rec.hstu_forward_v2 is unavailable"
    return None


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
    reason = _unavailable_reason()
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


class AscendHSTUAttentionMetadataBuilder(
    HSTUAttentionMetadataBuilderMixin, AscendAttentionMetadataBuilder
):
    _cudagraph_support = AttentionCGSupport.NEVER

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        del vllm_config, kv_cache_spec
        return AttentionCGSupport.NEVER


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
        result = _hstu_forward_v2(
            query,
            key,
            value,
            seq_offset=state.cu_seqlens_q,
            num_targets=state.num_targets,
            max_seq_len=state.max_seq_len,
            scale=1.0 / state.max_seq_len,
            alpha=self.scale,
        )
        return result.view(-1, self.num_heads, self.head_size)


class AscendHSTUAttentionBackend(HSTUAttentionBackend):
    @staticmethod
    def get_name() -> str:
        # vllm-ascend V2 requires the native name for its cache assertion.
        return "FLASH_ATTN"

    @staticmethod
    def get_impl_cls():
        return AscendHSTUAttentionImpl

    @staticmethod
    def get_builder_cls():
        return AscendHSTUAttentionMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return 0 < head_size <= 512 and head_size % 16 == 0

    @classmethod
    def supports_combination(cls, *args, **kwargs):
        reason = _unavailable_reason()
        if reason is not None:
            return reason
        return super().supports_combination(*args, **kwargs)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        del kv_cache_spec
        return AscendAttentionBackend.get_supported_kernel_block_sizes()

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
        implementation = getattr(AscendAttentionBackend, "get_kv_cache_shape", None)
        if implementation is not None:
            return implementation(num_blocks, block_size, num_kv_heads, head_size)
        return (2, num_blocks, block_size, num_kv_heads, head_size)
