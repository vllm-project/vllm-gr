# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""TorchNPU implementations of the native dense model layer contracts."""

from __future__ import annotations

import torch
from vllm import ir
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

IR_PROVIDER = "gr_ascend"


def _supports_rms_norm(x, weight, epsilon, variance_size=None):
    return (
        variance_size is None
        and weight is not None
        and x.device.type == "npu"
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == x.dtype
    )


def _supports_fused_add_rms_norm(x, x_residual, weight, epsilon, variance_size=None):
    return x_residual.dtype == x.dtype and _supports_rms_norm(x, weight, epsilon, variance_size)


@ir.ops.rms_norm.register_impl(IR_PROVIDER, supports_args=_supports_rms_norm)
def ascend_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> torch.Tensor:
    import torch_npu

    result, _ = torch_npu.npu_rms_norm(x, weight, epsilon)
    return result


@ir.ops.fused_add_rms_norm.register_impl(IR_PROVIDER, supports_args=_supports_fused_add_rms_norm)
def ascend_fused_add_rms_norm(
    x: torch.Tensor,
    x_residual: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch_npu

    result, _, residual = torch_npu.npu_add_rms_norm(x, x_residual, weight, epsilon)
    return result, residual


@SiluAndMul.register_oot
class AscendSiluAndMul(SiluAndMul):
    def forward_oot(self, x: torch.Tensor) -> torch.Tensor:
        import torch_npu

        return torch_npu.npu_swiglu(x, dim=-1)


@RotaryEmbedding.register_oot
class AscendRotaryEmbedding(RotaryEmbedding):
    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        import torch_npu

        # Cross-layer KV sharing can omit K; the paired vendor op needs both.
        if key is None:
            return self.forward_native(positions, query, key)

        positions = positions.flatten()
        rows = positions.shape[0]
        cache = self._match_cos_sin_cache_dtype(query)
        if (
            not torch.compiler.is_compiling()
            and self.is_neox_style
            and self.head_size == 128
            and self.rotary_dim == 128
            and query.device.type == "npu"
            and query.dtype in (torch.float16, torch.bfloat16)
            and key.dtype == query.dtype
            and rows > 0
        ):
            from ..runtime import is_a2_soc

            if is_a2_soc(torch.npu.get_soc_version()):
                from .rope import neox_rope_a2

                return neox_rope_a2(query, key, positions, cache)
        q, k = torch_npu.npu_mrope(
            positions,
            query.contiguous().view(rows, -1),
            key.contiguous().view(rows, -1),
            cache,
            self.head_size,
            mrope_section=[0, 0, 0],
            rotary_mode="half" if self.is_neox_style else "interleaved",
            cache_mode="default",
        )
        return q.view(query.shape), k.view(key.shape)
