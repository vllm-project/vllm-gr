# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Evaluate four BF16 taps directly from the prompt and the selected D1 record."""

import torch
import triton
import triton.language as tl

from .conv_layout import COMPACT_CONV_WIDTHS, DENSE_CONV_CHANNELS, DENSE_PLANE_DIM


@triton.jit
def _direct_conv(
    prompt,
    previous,
    parents,
    mixed,
    weight,
    output,
    token,
    stride: tl.constexpr,
    step: tl.constexpr,
    rows: tl.constexpr,
    channels: tl.constexpr,
    tile: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // (channels // tile)
    part = pid % (channels // tile)
    col = part * tile + tl.arange(0, tile)
    x0 = tl.load(prompt + step * channels + col)
    x1 = tl.load(prompt + (step + 1) * channels + col)
    if step == 0:
        x2 = tl.load(prompt + 2 * channels + col)
    else:
        parent = tl.load(parents + row)
        safe = tl.where((parent >= 0) & (parent < rows), parent, 0).to(tl.int32)
        x2 = tl.load(previous + safe * channels + col)
    x3 = tl.load(mixed + row * stride + col)
    if step == 0:
        tl.store(token + row * channels + col, x3)

    # Read the current weight in its original [channel, tap] order. This also
    # keeps in-place weight reloads visible to graph replay.
    idx = part * (tile * 4) + tl.arange(0, tile * 4)
    taps = tl.reshape(tl.load(weight + idx), (tile, 2, 2))
    even, odd = tl.split(taps)
    w0, w2 = tl.split(even)
    w1, w3 = tl.split(odd)
    acc = w0.to(tl.float32) * x0.to(tl.float32)
    acc += w1.to(tl.float32) * x1.to(tl.float32)
    acc += w2.to(tl.float32) * x2.to(tl.float32)
    acc += w3.to(tl.float32) * x3.to(tl.float32)
    y = acc / (1.0 + tl.exp(-acc))
    # Keep QK and V in separate contiguous planes for native RMSNorm.
    qk_dim = 2 * tile
    start = tl.where(part == 2, rows * qk_dim + row * tile, row * qk_dim + part * tile)
    dst = start + tl.arange(0, tile)
    tl.store(output + dst, y.to(tl.bfloat16))


def direct_conv(mixed, prompt, previous, parents, weight, step):
    """Return packed QK and V planes and the only frame needed by the next step."""
    if mixed.ndim != 2:
        raise ValueError("Invalid compact Qwen3.5 convolution geometry")
    rows, channels = mixed.shape
    dense = channels == DENSE_CONV_CHANNELS and rows in COMPACT_CONV_WIDTHS
    if (
        step not in (0, 1)
        or mixed.device.type != "npu"
        or not dense
        or mixed.stride(1) != 1
        or not channels <= mixed.stride(0) <= torch.iinfo(torch.int32).max // rows
        or weight.shape != (channels, 4)
        or prompt.shape != (1, 3, channels)
        or previous.shape != (prompt.shape if step == 0 else mixed.shape)
        or parents.shape != (rows,)
        or parents.dtype != torch.long
        or parents.device != mixed.device
        or not parents.is_contiguous()
        or mixed.dtype != torch.bfloat16
        or any(
            t.dtype != mixed.dtype or t.device != mixed.device or not t.is_contiguous()
            for t in (weight, prompt, previous)
        )
    ):
        raise ValueError("Invalid compact Qwen3.5 convolution geometry")
    output = mixed.new_empty((rows * channels,))
    token = mixed.new_empty(mixed.shape) if step == 0 else None
    tile = DENSE_PLANE_DIM
    _direct_conv[(rows * (channels // tile),)](
        prompt,
        previous,
        parents,
        mixed,
        weight,
        output,
        token if token is not None else output,
        mixed.stride(0),
        step,
        rows,
        channels,
        tile,
    )
    return output, token
