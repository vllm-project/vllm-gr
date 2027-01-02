# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Two-step GDN Decode for a shared Qwen3.5 prompt on Ascend."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class GDNDelta(NamedTuple):
    """D1 records the factors of S1 = exp(g) * S0 + u k^T, one row per beam."""

    prompt: torch.Tensor
    key: torch.Tensor
    update: torch.Tensor
    log_decay: torch.Tensor


@triton.jit
def _bounded_parent(parents, beam, width):
    # Keep the int64 index until the bounds check so it cannot wrap to a valid sibling.
    parent = tl.load(parents + beam)
    return tl.where((parent >= 0) & (parent < width), parent, 0).to(tl.int32)


@triton.jit(do_not_specialize=["PREV_WIDTH"])
def _delta_step(
    Q,
    K,
    V,
    G,
    BETA,
    S0,
    PARENTS,
    K1,
    U1,
    G1,
    OUT,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SCALE: tl.constexpr,
    PREV_WIDTH,
    LAST: tl.constexpr,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    KP_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    head = row % HEADS
    i = tl.arange(0, DIM)
    beam = row // HEADS
    qk = head * DIM + i
    # Match CANN's FP32 scaling before reduction and BF16 store between steps.
    q = tl.load(Q + beam * Q_STRIDE + qk).to(tl.float32) * SCALE
    k = tl.load(K + beam * K_STRIDE + qk).to(tl.float32)
    v = tl.load(V + beam * V_STRIDE + head * DIM + i).to(tl.float32)
    decay = tl.exp(tl.load(G + row))
    beta = tl.load(BETA + row).to(tl.float32)
    offsets = (head * DIM + i[:, None]) * DIM + i[None, :]
    state = tl.load(S0 + offsets).to(tl.float32)
    if LAST:
        # Parents refer to immutable D1 rows. Siblings never write the same slot.
        parent = _bounded_parent(PARENTS, beam, PREV_WIDTH)
        parent_row = parent * HEADS + head
        key = tl.load(K1 + parent * KP_STRIDE + qk).to(tl.float32)
        update = tl.load(U1 + parent_row * DIM + i)
        alpha = tl.exp(tl.load(G1 + parent_row))
        restored = tl.fma(update[:, None], key[None, :], alpha * state)
        state = restored.to(tl.bfloat16).to(tl.float32)
    prior = decay * state
    u = (v - tl.sum(prior * k[None, :], axis=1)) * beta
    if not LAST:
        tl.store(U1 + row * DIM + i, u)
    # The current output consumes FP32 state. D2 has no successor to store for.
    cur = tl.fma(u[:, None], k[None, :], prior)
    out = tl.sum(cur * q[None, :], axis=1)
    tl.store(OUT + row * DIM + i, out.to(tl.bfloat16))


@triton.jit
def _restore_tile(
    base,
    K1,
    U1,
    G1,
    parent,
    head,
    vi,
    ki,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    KP: tl.constexpr,
):
    pr = parent * HEADS + head
    key = tl.load(K1 + parent * KP + head * DIM + ki).to(tl.float32)
    update = tl.load(U1 + pr * DIM + vi)
    alpha = tl.exp(tl.load(G1 + pr))
    restored = tl.fma(update[:, None], key[None, :], alpha * base)
    return restored.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _row_output(
    Q,
    K,
    V,
    G,
    BETA,
    U1,
    OUT,
    state,
    beam,
    head,
    vi,
    ki,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SCALE: tl.constexpr,
    LAST: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
):
    row = beam * HEADS + head
    qk = head * DIM + ki
    q = tl.load(Q + beam * QS + qk).to(tl.float32) * SCALE
    k = tl.load(K + beam * KS + qk).to(tl.float32)
    v = tl.load(V + beam * VS + head * DIM + vi).to(tl.float32)
    decay = tl.exp(tl.load(G + row))
    beta = tl.load(BETA + row).to(tl.float32)
    prior = decay * state
    u = (v - tl.sum(prior * k[None, :], axis=1)) * beta
    if not LAST:
        tl.store(U1 + row * DIM + vi, u)
    cur = tl.fma(u[:, None], k[None, :], prior)
    out = tl.sum(cur * q[None, :], axis=1)
    tl.store(OUT + row * DIM + vi, out.to(tl.bfloat16))


@triton.jit(do_not_specialize=["PREV_WIDTH"])
def _beam_tile(
    Q,
    K,
    V,
    G,
    BETA,
    S0,
    PARENTS,
    K1,
    U1,
    G1,
    OUT,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SCALE: tl.constexpr,
    PREV_WIDTH,
    LAST: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    KP: tl.constexpr,
    BG: tl.constexpr,
    BV: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid % (DIM // BV)
    head = (pid // (DIM // BV)) % HEADS
    first = (pid // ((DIM // BV) * HEADS)) * BG
    vi = tile * BV + tl.arange(0, BV)
    ki = tl.arange(0, DIM)
    offsets = (head * DIM + vi[:, None]) * DIM + ki[None, :]
    shared = tl.load(S0 + offsets).to(tl.float32)
    # Immutable parent runs may end anywhere. Reset at each independent tile.
    prev = -1
    for j in tl.static_range(BG):
        beam = first + j
        if LAST:
            parent = _bounded_parent(PARENTS, beam, PREV_WIDTH)
            if j == 0:
                state = _restore_tile(shared, K1, U1, G1, parent, head, vi, ki, HEADS, DIM, KP)
            elif parent != prev:
                state = _restore_tile(shared, K1, U1, G1, parent, head, vi, ki, HEADS, DIM, KP)
            prev = parent
        else:
            state = shared
        _row_output(
            Q,
            K,
            V,
            G,
            BETA,
            U1,
            OUT,
            state,
            beam,
            head,
            vi,
            ki,
            HEADS,
            DIM,
            SCALE,
            LAST,
            QS,
            KS,
            VS,
        )


# (beams per program, rows per value-head tile) for D1 and D2.
_TILES = ((2, 64), (8, 64))


def delta_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    prior: torch.Tensor | GDNDelta,
    parents: torch.Tensor,
    *,
    step: int,
) -> tuple[torch.Tensor, GDNDelta]:
    """Read the previous stage without gathering a per-beam state matrix."""
    if v.device.type != "npu":
        raise ValueError("Qwen3.5 incremental GDN Decode requires NPU tensors")
    if step == 0 and isinstance(prior, torch.Tensor):
        record = GDNDelta(
            prior,
            k,
            torch.empty_like(v, dtype=torch.float32, memory_format=torch.contiguous_format),
            g,
        )
    elif step == 1 and isinstance(prior, GDNDelta):
        record = prior
    else:
        raise ValueError("Expected a shared GDN prompt at step 0 or its delta at step 1")

    if v.ndim != 3 or q.ndim != 3 or record.update.ndim != 3:
        raise ValueError("Expected three-dimensional GDN values and updates")
    rows, heads, dim = v.shape
    prev_width = record.update.size(0)
    if (
        rows < 1
        or prev_width < 1
        or (heads, dim) != (16, 128)
        or q.shape != v.shape
        or k.shape != q.shape
        or g.shape != (rows, heads)
        or beta.shape != g.shape
        or parents.shape != (rows,)
        or parents.dtype != torch.long
        or record.prompt.shape != (1, heads, dim, dim)
        or record.key.shape != (prev_width, heads, dim)
        or record.update.shape != (prev_width, heads, dim)
        or record.log_decay.shape != (prev_width, heads)
        or any(t.dtype != torch.bfloat16 for t in (q, k, v, beta, record.prompt, record.key))
        or any(t.dtype != torch.float32 for t in (g, record.update, record.log_decay))
        or any(t.device != v.device for t in (q, k, g, beta, parents, *record))
        or any(
            t.stride()[1:] != (dim, 1)
            or not heads * dim <= t.stride(0) <= torch.iinfo(torch.int32).max // t.size(0)
            for t in (q, k, v, record.key)
        )
        or any(
            not t.is_contiguous()
            for t in (g, beta, parents, record.prompt, record.update, record.log_decay)
        )
    ):
        raise ValueError("Invalid input layout for Qwen3.5 incremental GDN Decode")

    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    group, block = _TILES[step]
    if rows % group == 0:
        grid = (rows // group * heads * (dim // block),)
        _beam_tile[grid](
            q,
            k,
            v,
            g,
            beta,
            record.prompt,
            parents,
            record.key,
            record.update,
            record.log_decay,
            out,
            heads,
            dim,
            dim**-0.5,
            prev_width,
            step == 1,
            q.stride(0),
            k.stride(0),
            v.stride(0),
            record.key.stride(0),
            group,
            block,
        )
        return out, record
    _delta_step[(rows * heads,)](
        q,
        k,
        v,
        g,
        beta,
        record.prompt,
        parents,
        record.key,
        record.update,
        record.log_decay,
        out,
        heads,
        dim,
        dim**-0.5,
        prev_width,
        step == 1,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        record.key.stride(0),
    )
    return out, record
