# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Two-step GDN Decode for a shared Qwen3.5 prompt on Ascend 950."""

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
    LAST: tl.constexpr,
):
    # One program per (beam, value head). Two value heads share a Q/K head.
    row = tl.program_id(0)
    head = row % HEADS
    i = tl.arange(0, DIM)
    qk = (row // 2) * DIM + i
    # Match CANN's FP32 scaling before reduction and BF16 store between steps.
    q = tl.load(Q + qk).to(tl.float32) * SCALE
    k = tl.load(K + qk).to(tl.float32)
    v = tl.load(V + row * DIM + i).to(tl.float32)
    decay = tl.exp(tl.load(G + row))
    beta = tl.load(BETA + row).to(tl.float32)
    offsets = (head * DIM + i[:, None]) * DIM + i[None, :]
    state = tl.load(S0 + offsets).to(tl.float32)
    if LAST:
        # Parents refer to immutable D1 rows. Siblings never write the same slot.
        parent = tl.load(PARENTS + row // HEADS).to(tl.int32)
        # The convolution gather checks the same indices. Bound raw pointer
        # offsets even if an invalid index fails asynchronously on the device.
        parent_row = tl.where((parent >= 0) & (parent < 128), parent, 0) * HEADS + head
        key = tl.load(K1 + (parent_row // 2) * DIM + i).to(tl.float32)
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
    """Read the graph's previous stage without gathering a per-beam state matrix."""
    if step == 0 and isinstance(prior, torch.Tensor):
        record = GDNDelta(prior, k, torch.empty_like(v, dtype=torch.float32), g)
    elif step == 1 and isinstance(prior, GDNDelta):
        record = prior
    else:
        raise ValueError("Expected a shared GDN prompt at step 0 or its delta at step 1")

    rows, heads, dim = v.shape
    if (
        v.shape != (128, 32, 128)
        or q.shape != (rows, heads // 2, dim)
        or k.shape != q.shape
        or g.shape != (rows, heads)
        or beta.shape != g.shape
        or parents.shape != (rows,)
        or parents.dtype != torch.long
        or record.prompt.shape != (1, heads, dim, dim)
        or record.key.shape != k.shape
        or record.update.shape != v.shape
        or record.log_decay.shape != g.shape
        or any(t.dtype != torch.bfloat16 for t in (q, k, v, beta, record.prompt, record.key))
        or any(t.dtype != torch.float32 for t in (g, record.update, record.log_decay))
        or any(
            t.device != v.device or not t.is_contiguous()
            for t in (q, k, v, g, beta, parents, *record)
        )
    ):
        raise ValueError("Invalid input layout for Qwen3.5 incremental GDN Decode")

    out = torch.empty_like(v)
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
        step == 1,
    )
    return out, record
