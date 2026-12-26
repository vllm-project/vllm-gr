# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""CUDA HSTU backend using FBGEMM and FlashAttention metadata."""

from __future__ import annotations

import torch
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionMetadataBuilder,
)

from vllm_gr.v1.attention.backends.hstu_attn import (
    HSTUAttentionBackend,
    HSTUAttentionImpl,
    HSTUAttentionMetadata,
    HSTUAttentionMetadataBuilderMixin,
    build_hstu_attention_metadata,
)

_HSTU_ATTN_OP = "vllm_gr::hstu_attn_forward"
_CUDA_HSTU_SUPPORTED_MAJORS = (8, 9, 10)
# FBGEMM d6249db builds only sm_120a for 12.x; SM121 has no compatible image.
_CUDA_HSTU_SM120_CAPABILITY = (12, 0)
_CUDA_HSTU_SUPPORTED_HEAD_SIZES = (32, 64, 128, 256)
_SM100_HSTU_SUPPORTED_HEAD_SIZES = (64, 128, 256)
# FBGEMM d6249db routes FP16/BF16 on SM120 to hstu_varlen_fwd_80.
_SM100_MAJOR = 10


def _cuda_capability(device: torch.device | None = None) -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability(device)
    return int(major), int(minor)


def _is_supported_capability(capability: tuple[int, int] | None) -> bool:
    if capability is None:
        return False
    major, minor = capability
    return major in _CUDA_HSTU_SUPPORTED_MAJORS or (major, minor) == _CUDA_HSTU_SM120_CAPABILITY


def _supported_head_sizes(capability: tuple[int, int] | None) -> tuple[int, ...]:
    if capability is None:
        return _CUDA_HSTU_SUPPORTED_HEAD_SIZES
    if not _is_supported_capability(capability):
        return ()
    if capability[0] == _SM100_MAJOR:
        return _SM100_HSTU_SUPPORTED_HEAD_SIZES
    return _CUDA_HSTU_SUPPORTED_HEAD_SIZES


def _validate_head_size(capability: tuple[int, int] | None, head_size: int) -> None:
    supported_head_sizes = _supported_head_sizes(capability)
    if not supported_head_sizes:
        raise ValueError(
            "CUDA HSTU requires compute capability in "
            f"{_CUDA_HSTU_SUPPORTED_MAJORS} or {_CUDA_HSTU_SM120_CAPABILITY}, got {capability}"
        )
    if head_size not in supported_head_sizes:
        raise ValueError(f"CUDA HSTU requires head_size in {supported_head_sizes}, got {head_size}")


def _get_hstu_attn():
    from hstu import hstu_attn_varlen_func

    return hstu_attn_varlen_func


_VERIFIED_HSTU_HEAD_SIZES: set[tuple[int | None, torch.dtype, int]] = set()


def _verify_hstu_head_size(device: torch.device, dtype: torch.dtype, head_size: int) -> None:
    """Probe the installed HSTU build for this dtype and head size.

    FBGEMM selects its head-size specialization at build time. A build that
    omits the requested branch can return an unwritten output instead of
    raising, so compare a tiny known input with its numerical reference once
    per device, dtype, and head size.
    """
    key = (device.index, dtype, head_size)
    if key in _VERIFIED_HSTU_HEAD_SIZES:
        return

    state = build_hstu_attention_metadata([4], [1], context_len=1, device=device)
    rows = state.packed_tokens
    q = torch.ones((rows, 2, head_size), dtype=dtype, device=device)
    out = hstu_attn_forward(
        q,
        q,
        q,
        state.cu_seqlens_q,
        state.cu_seqlens_q,
        state.max_seq_len,
        state.max_seq_len,
        state.scaling_seqlen,
        1.0,
        None,
        state.num_targets,
    )

    index = torch.arange(rows, device=device)
    allowed = index[:, None] >= index[None, :]
    allowed = allowed & (index[None, :] < rows - 1)
    allowed.fill_diagonal_(True)
    scores = torch.einsum("thd,shd->hts", q.float(), q.float())
    reference = torch.einsum(
        "hts,shd->thd",
        torch.nn.functional.silu(scores) * allowed[None] / state.scaling_seqlen,
        q.float(),
    )
    if not bool(torch.isfinite(out).all()) or not torch.allclose(
        out.float(), reference, rtol=2e-2, atol=2e-2
    ):
        raise RuntimeError(
            f"Installed HSTU extension does not support head_size={head_size}, dtype={dtype} "
            f"on {device}: its numerical probe failed. Rebuild it with the required "
            "HSTU_DISABLE_HDIM* flags set to FALSE and the matching "
            "HSTU_ARCH_LIST/TORCH_CUDA_ARCH_LIST; see the HSTU build guide."
        )

    _VERIFIED_HSTU_HEAD_SIZES.add(key)


@torch.library.custom_op(_HSTU_ATTN_OP, mutates_args=())
def hstu_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    scaling_seqlen: int,
    alpha: float,
    num_contexts: torch.Tensor | None,
    num_targets: torch.Tensor | None,
) -> torch.Tensor:
    return _get_hstu_attn()(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=None,
        seqused_k=None,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        scaling_seqlen=scaling_seqlen,
        num_contexts=num_contexts,
        num_targets=num_targets,
        target_group_size=1,
        window_size=(-1, 0),
        alpha=alpha,
        rab=None,
        has_drab=False,
    )


@hstu_attn_forward.register_fake
def _hstu_attn_forward_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    scaling_seqlen: int,
    alpha: float,
    num_contexts: torch.Tensor | None,
    num_targets: torch.Tensor | None,
) -> torch.Tensor:
    del k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scaling_seqlen
    del alpha, num_contexts, num_targets
    return torch.empty_like(q)


class CudaHSTUAttentionMetadataBuilder(
    HSTUAttentionMetadataBuilderMixin, FlashAttentionMetadataBuilder
):
    _cudagraph_support = AttentionCGSupport.NEVER

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        del vllm_config, kv_cache_spec
        return AttentionCGSupport.NEVER


class CudaHSTUAttentionImpl(HSTUAttentionImpl):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        _validate_head_size(_cuda_capability(), self.head_size)
        if self.num_heads != self.num_kv_heads:
            raise ValueError(
                "CUDA HSTU requires equal query and KV head counts, "
                f"got {self.num_heads} and {self.num_kv_heads}"
            )

    def _forward_hstu_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        state: HSTUAttentionMetadata,
    ) -> torch.Tensor:
        device = query.device
        # FBGEMM dispatches on the current CUDA device, so validate the
        # capability of query.device and call the operator in its context.
        context = torch.accelerator.device_index(device.index if device.type == "cuda" else None)
        with context:
            capability = _cuda_capability(device)
            _validate_head_size(capability, self.head_size)
            _verify_hstu_head_size(device, query.dtype, self.head_size)
            result = hstu_attn_forward(
                query,
                key,
                value,
                state.cu_seqlens_q,
                state.cu_seqlens_q,
                state.max_seq_len,
                state.max_seq_len,
                state.scaling_seqlen,
                self.scale,
                None,
                state.num_targets,
            )
            if (
                capability is not None
                and capability[0] == _SM100_MAJOR
                and state.scaling_seqlen != state.max_seq_len
            ):
                # FBGEMM's SM100 kernel ignores scaling_seqlen and divides by
                # max_seqlen_q. Re-apply the divisor expected by the other paths.
                result = result * (state.max_seq_len / state.scaling_seqlen)
            return result


class CudaHSTUAttentionBackend(HSTUAttentionBackend):
    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability | None) -> bool:
        return capability is not None and _is_supported_capability(
            (capability.major, capability.minor)
        )

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in _supported_head_sizes(_cuda_capability())

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return CudaHSTUAttentionImpl

    @staticmethod
    def get_builder_cls():
        return CudaHSTUAttentionMetadataBuilder

    @classmethod
    def get_supported_kernel_block_sizes(cls, kv_cache_spec=None) -> list[int]:
        del kv_cache_spec
        return [32, 64]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        del default_block_size
        return 32

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "",
    ) -> tuple[int, ...]:
        implementation = getattr(FlashAttentionBackend, "get_kv_cache_shape", None)
        if implementation is not None:
            return implementation(
                num_blocks,
                block_size,
                num_kv_heads,
                head_size,
                cache_dtype_str,
            )
        return (2, num_blocks, block_size, num_kv_heads, head_size)
