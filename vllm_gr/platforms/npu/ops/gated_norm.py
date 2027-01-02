# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 gated RMSNorm with a single BF16 rounding after the gate."""

import torch
import triton
import triton.language as tl

from ..soc import get_vector_core_count
from .gemma_norm import _fold, _inverse_rms


@triton.jit
def _gated_norm(X, Z, W, Y, blocks, eps: tl.constexpr, stride: tl.constexpr, tile: tl.constexpr):
    col = tl.arange(0, 128)
    gamma = tl.load(W + col).to(tl.float32)
    for block in tl.range(tl.program_id(0), blocks, tl.num_programs(0)):
        offsets = tl.arange(0, tile)[:, None] * 128 + col[None, :]
        start = block * tile * 128
        x = tl.load(X + start + offsets).to(tl.float32)
        z = tl.load(Z + block * stride + offsets).to(tl.float32)
        squares = _fold(x * x, tile, 64)
        inverse = _inverse_rms(tl.sum(squares, axis=1) * (1.0 / 128.0) + eps)
        gate = z / (1.0 + tl.exp(-z))
        value = ((x * inverse[:, None]) * gamma[None, :]) * gate
        tl.store(Y + start + offsets, value.to(tl.bfloat16))


def gated_norm(norm, x, z):
    """Handle contiguous Z and the strided Z slice of a packed QKVZ projection."""
    w = norm.weight
    if not (
        x.ndim == 3
        and x.shape[1:] == (16, 128)
        and x.is_contiguous()
        and z.shape == x.shape
        and z.stride()[1:] == (128, 1)
        and z.stride(0) in (2048, 8192)
        and 0 < x.size(0) <= (2**31 - 1) // z.stride(0)
        and w.shape == (128,)
        and w.is_contiguous()
        and x.dtype == z.dtype == torch.bfloat16
        and w.dtype in (torch.bfloat16, torch.float32)
        and x.device == z.device == w.device
        and norm.group_size is None
        and norm.norm_before_gate
        and norm.activation in ("silu", "swish")
    ):
        return norm.forward_native(x, z)
    # Packed Z has a gap between tokens. Only combine tokens for the flat layout.
    pair = z.stride(0) == 2048 and x.size(0) % 2 == 0
    tile = 32 if pair else 16
    blocks = x.size(0) * 16 // tile
    y = torch.empty_like(x)
    grid = (min(get_vector_core_count(x.get_device()), blocks),)
    _gated_norm[grid](x, z, w, y, blocks, norm.eps, z.stride(0) * (tile // 16), tile)
    return y
