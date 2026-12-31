# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""In-place parent gather across disjoint bands on the serving stream."""

import torch
import triton
import triton.language as tl

from ...beam.sid_plan import Expansion, history_tile


@triton.jit
def _expand(
    src,
    dst,
    parents,
    B: tl.constexpr,
    W: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    T: tl.constexpr,
    TILE: tl.constexpr,
    STASH: tl.constexpr,
):
    pid = tl.program_id(0)
    group = pid // (W // TILE)
    head = group % H
    bank = group // H
    rows = pid % (W // TILE) * TILE + tl.arange(0, TILE)
    p = tl.load(parents + (bank % B) * W + rows).to(tl.int32)
    col = tl.arange(0, 128 * S)
    base = (bank * W * H + head) * 128
    data = tl.load(src + base * S + p[:, None] * (H * S * 128) + col[None, :])
    if STASH:
        # Flatten each history item into the free slot of an earlier plane.
        old = col // 128
        r = ((bank // B * S + old) * B + bank % B) * W * H + head
        target = ((r[None, :] + rows[:, None] * H) * T + S) * 128 + col[None, :] % 128
    else:
        target = base * T + rows[:, None] * (H * T * 128) + col[None, :]
    tl.store(dst + target, data)


@triton.jit
def _restore(kv, N: tl.constexpr, LO: tl.constexpr, S: tl.constexpr):
    index = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.arange(0, 128)
    plane = index // N
    src = index * (S + 1) + S
    dst = ((LO + plane // S) * N + index % N) * (S + 1) + plane % S
    data = tl.load(kv + src[:, None] * 128 + col[None, :])
    tl.store(kv + dst[:, None] * 128 + col[None, :], data)


def advance(storage: torch.Tensor, parents: torch.Tensor, live: int, plan: Expansion):
    _, layers, batch, width, heads, steps, dim = storage.shape
    tile = history_tile(width, live)
    if not (
        plan.planes == 2 * layers
        and steps in (2, 3)
        and dim == 128
        and tile
        and 1 <= live < steps
        and parents.shape == (batch, width)
        and parents.device == storage.device
        and parents.dtype in (torch.int32, torch.int64)
    ):
        raise ValueError("Invalid compact Beam reorder")
    parents = parents.contiguous()
    n = batch * width * heads
    flat = storage.view(-1)
    stride = n * 128
    offset = plan.planes * stride
    if live == 1 and steps == 3:
        _expand[(plan.planes * n // tile,)](
            flat, flat[offset:], parents, batch, width, heads, 1, 2, tile, False
        )
        return
    for lo, hi in plan.bands:
        _expand[((hi - lo) * n // tile,)](
            flat[offset + lo * live * stride :],
            flat[lo * steps * stride :],
            parents,
            batch,
            width,
            heads,
            live,
            steps,
            tile,
            False,
        )
    lo = plan.planes - plan.tail
    _expand[(plan.tail * n // tile,)](
        flat[offset + lo * live * stride :],
        flat,
        parents,
        batch,
        width,
        heads,
        live,
        steps,
        tile,
        True,
    )
    _restore[(plan.tail * live * n // 32,)](flat, n, lo, live)
