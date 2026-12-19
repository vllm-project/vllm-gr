# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Feed native Ascend MXFP activations directly to compatible Linear layers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias

import torch
from torch import nn

from .mxfp import MXFormat

if TYPE_CHECKING:
    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

    Quantized: TypeAlias = PreparedLinearInput | tuple[torch.Tensor, torch.Tensor]


class _MXActivation(nn.Module):
    def __init__(self, *, fmt: MXFormat) -> None:
        super().__init__()
        self.fmt = fmt
        self.round_mode = "round" if fmt is MXFormat.MXFP4 else "rint"
        if fmt is MXFormat.MXFP4:
            import torch_npu

            self.dst_type = torch_npu.float4_e2m1fn_x2
        else:
            self.dst_type = torch.float8_e4m3fn

    def _prepare(self, q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> Quantized:
        if self.fmt is MXFormat.MXFP4:
            from vllm_ascend.quantization.prepared_linear_input import (
                PreparedLinearInput,
            )

            return PreparedLinearInput(q, scale, dtype)
        if q.dtype == torch.uint8:
            q = q.view(torch.float8_e4m3fn)
        return q, scale


class MXRMSNorm(_MXActivation):
    """Preserve the original parameter path and BF16 residual stream."""

    def __init__(self, norm: Any, *, fmt: MXFormat) -> None:
        super().__init__(fmt=fmt)
        self.weight = norm.weight
        self.variance_epsilon = norm.variance_epsilon

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Quantized | tuple[Quantized, torch.Tensor]:
        if residual is None:
            q, scale, *_ = torch.ops.npu.npu_rms_norm_dynamic_mx_quant(
                x,
                self.weight,
                epsilon=self.variance_epsilon,
                dst_type=self.dst_type,
                round_mode=self.round_mode,
            )
            return self._prepare(q, scale, x.dtype)
        q, updated, scale, *_ = torch.ops.npu.npu_add_rms_norm_dynamic_mx_quant(
            x,
            residual,
            self.weight,
            epsilon=self.variance_epsilon,
            dst_type=self.dst_type,
            round_mode=self.round_mode,
        )
        return self._prepare(q, scale, x.dtype), updated


class MXSwiGLU(_MXActivation):
    """Quantize the gate activation and product in the native SwiGLU op."""

    def forward(self, x: torch.Tensor) -> Quantized:
        q, scale = torch.ops.npu.npu_swiglu_mx_quant(
            x,
            activate_left=True,
            swiglu_mode=0,
            dst_type=self.dst_type,
            round_mode=self.round_mode,
            scale_alg=0,
        )
        return self._prepare(q, scale, x.dtype)
