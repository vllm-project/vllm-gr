# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-pass residual Gemma RMSNorm for Ascend 950."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice

from ..soc import get_vector_core_count


@triton.jit
def _fold(values, rows: tl.constexpr, half: tl.constexpr):
    left = extract_slice(values, offsets=(0, 0), sizes=(rows, half), strides=(1, 1))
    right = extract_slice(values, offsets=(0, half), sizes=(rows, half), strides=(1, 1))
    return left + right


@triton.jit
def _mean_square(total, tile: tl.constexpr, width: tl.constexpr):
    # Match the FP32 mean on Ascend. Each 1024-column group must reach
    # 64 lanes before the two groups can be added elementwise.
    groups: tl.constexpr = tile * (width // 1024)
    squares = tl.reshape(total * total, (groups, 1024))
    partial = _fold(squares, groups, 512)
    partial = _fold(partial, groups, 256)
    partial = _fold(partial, groups, 128)
    if width == 2048:
        lanes = tl.sum(tl.reshape(partial, (groups, 2, 64)), axis=1)
        lanes = _fold(tl.reshape(lanes, (tile, 128)), tile, 64)
    else:
        # Keep the compiler from flattening the last two reductions.
        lanes = _fold(partial, tile, 64)
    return tl.sum(lanes, axis=1) / width


@triton.jit
def _inverse_rms(variance):
    # CANN rsqrt uses a vector sqrt followed by high-precision division.
    # Check the adjacent FP32 quotient in the direction of the exact residual.
    root = tl.sqrt(variance)
    estimate = 1.0 / root
    one = tl.full(variance.shape, 1.0, tl.float32)
    error = tl.fma(-root, estimate, one)
    bits = estimate.to(tl.int32, bitcast=True)
    neighbor = (bits + tl.where(error < 0.0, -1, 1)).to(tl.float32, bitcast=True)
    correction = tl.fma(-root, neighbor, one)
    return tl.where(tl.abs(correction) < tl.abs(error), neighbor, estimate)


@triton.jit
def _add_gemma_norm(
    x,
    residual,
    weight,
    output,
    skip,
    rows,
    width: tl.constexpr,
    tile: tl.constexpr,
    eps: tl.constexpr,
    aligned: tl.constexpr,
):
    cols = tl.arange(0, width)
    gamma = tl.load(weight + cols).to(tl.float32) + 1.0
    for block in tl.range(tl.program_id(0), tl.cdiv(rows, tile), tl.num_programs(0)):
        row = block * tile + tl.arange(0, tile)
        offsets = row[:, None] * width + cols[None, :]
        if aligned:
            total = tl.load(x + offsets).to(tl.float32)
            total += tl.load(residual + offsets).to(tl.float32)
            tl.store(skip + offsets, total.to(tl.bfloat16))
        else:
            mask = row[:, None] < rows
            total = tl.load(x + offsets, mask, 0.0).to(tl.float32)
            total += tl.load(residual + offsets, mask, 0.0).to(tl.float32)
            tl.store(skip + offsets, total.to(tl.bfloat16), mask)
        inverse = _inverse_rms(_mean_square(total, tile, width) + eps)
        normalized = (total * inverse[:, None]) * gamma[None, :]
        if aligned:
            tl.store(output + offsets, normalized.to(tl.bfloat16))
        else:
            tl.store(output + offsets, normalized.to(tl.bfloat16), mask)


def add_gemma_norm(x, residual, weight, eps):
    """Return None for layouts outside the validated BF16 tiles."""
    if (
        x.ndim != 2
        or x.device.type != "npu"
        # The reduction order and local memory footprint depend on width.
        or x.shape[1] not in (1024, 2048)
        or x.shape != residual.shape
        or weight.shape != (x.shape[1],)
        or not x.numel()
        or x.numel() > torch.iinfo(torch.int32).max
        or any(
            t.dtype != torch.bfloat16 or t.device != x.device or not t.is_contiguous()
            for t in (x, residual, weight)
        )
    ):
        return None
    rows, width = x.shape
    # CANN can switch to a different FP32 reduction tree for uneven row
    # partitions. Leave these shapes to GemmaRMSNorm.forward_native.
    if rows > 32 and rows % 8:
        return None
    cores = get_vector_core_count(x.get_device())
    tile = 4 if rows >= 4 * cores and rows % 4 == 0 else 2
    output, skip = torch.empty_like(x), torch.empty_like(x)
    _add_gemma_norm[(min(cores, triton.cdiv(rows, tile)),)](
        x, residual, weight, output, skip, rows, width, tile, eps, rows % tile == 0
    )
    return output, skip
