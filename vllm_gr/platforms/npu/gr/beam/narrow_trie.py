# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-sort candidate selection for narrow, compact fixed-depth tries."""

import torch
import triton
import triton.language as tl


@triton.jit
def _next_node(
    OFF,
    TOK,
    PREFIX,
    row,
    node,
    ok,
    step: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    off = tl.load(OFF + node)
    end = tl.load(OFF + node + 1)
    child = off[:, None] + tl.arange(0, BC)[None, :]
    valid = ok[:, None] & (child < end[:, None])
    safe = tl.where(valid, child, 0)
    token = tl.load(TOK + safe)
    goal = tl.load(PREFIX + row * SR + step * SC)
    match = valid & (token == goal[:, None])
    # Use one-based addresses to keep the first edge distinguishable from a miss.
    chosen = tl.max(tl.where(match, safe + 1, 0), axis=1)
    return tl.maximum(chosen - 1, 0), chosen > 0


@triton.jit
def _finite_paths(
    X,
    PREFIX,
    O0,
    T0,
    O1,
    T1,
    O2,
    T2,
    OFF,
    TOK,
    MAP,
    IDS,
    VALS,
    N: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
    SX: tl.constexpr,
    STEP: tl.constexpr,
    WIDTH: tl.constexpr,
    BR: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    BC: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    live = r < N
    row = tl.minimum(r, N - 1)
    node = tl.full((BR,), 0, tl.int32)
    if STEP >= 1:
        node, live = _next_node(O0, T0, PREFIX, row, node, live, 0, SR, SC, BR, B0)
    if STEP >= 2:
        node, live = _next_node(O1, T1, PREFIX, row, node, live, 1, SR, SC, BR, B1)
    if STEP >= 3:
        node, live = _next_node(O2, T2, PREFIX, row, node, live, 2, SR, SC, BR, B2)
    col = tl.arange(0, BC)
    start = tl.load(OFF + node)
    stop = tl.load(OFF + node + 1)
    ix = start[:, None] + col[None, :]
    valid = live[:, None] & (ix < stop[:, None])
    token = tl.load(TOK + tl.where(valid, ix, 0))
    loc = tl.load(MAP + token)
    values = tl.load(X + row[:, None] * SX + loc)
    valid = valid & (values == values) & (tl.abs(values.to(tl.float32)) < float("inf"))
    dest = r[:, None] * WIDTH + col[None, :]
    mask = (r[:, None] < N) & (col[None, :] < WIDTH)
    tl.store(IDS + dest, loc, mask=mask)
    tl.store(VALS + dest, tl.where(valid, values.to(tl.float32), -float("inf")), mask=mask)


def select_narrow_trie(logits, metadata, levels, projection):
    """Return finite legal logits and local IDs for stable Top-K selection."""
    rows = logits.shape[0]
    step = metadata.current_step
    w = levels[step][2].numel()
    ids = torch.empty((rows, w), dtype=torch.int32, device=logits.device)
    values = torch.empty_like(ids, dtype=torch.float32)
    blocks = [
        max(8, triton.next_power_of_2(level[2].numel())) if i <= step else 8
        for i, level in enumerate(levels)
    ]
    _finite_paths[(triton.cdiv(rows, 8),)](
        logits,
        metadata.prefix_token_ids,
        *levels[0][:2],
        *levels[1][:2],
        *levels[2][:2],
        *levels[step][:2],
        projection.token_to_column[step],
        ids,
        values,
        rows,
        *metadata.prefix_token_ids.stride(),
        logits.stride(0),
        step,
        w,
        8,
        *blocks[:3],
        blocks[step],
    )
    return values, ids
