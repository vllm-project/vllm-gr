# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-sort candidate selection for narrow, compact fixed-depth tries."""

import torch
import triton
import triton.language as tl

from vllm_gr.constraints.scoring import INVALID_LOGIT

from .candidate_topk import _cores, _finalize, _normalizer_sum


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
    tl.store(IDS + dest, token, mask=mask)
    tl.store(VALS + dest, tl.where(valid, values.to(tl.float32), -float("inf")), mask=mask)


def select_narrow_trie(logits, metadata, levels, projection):
    """Sort a root's legal children once, then apply the standard Beam scoring.

    CSR children already follow global token order. For a single tile, the
    merge order is the stable sort order and the index table holds token IDs.
    """
    rows = logits.shape[0]
    step = metadata.current_step
    w = levels[step][2].numel()
    k = metadata.top_k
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
    ranked, order = torch.sort(values, dim=-1, descending=True, stable=True)
    temp = metadata.temperatures
    stride = 0 if temp.numel() == 1 else temp.stride(0)
    sums = values.new_empty(rows)
    cores = min(_cores(logits.device.index), rows)
    # Use the same reduction width as the smallest stock candidate workspace.
    _normalizer_sum[(cores,)](values, temp, ranked, sums, rows, w, w, 1, stride, w, 1, 1024, cores)
    tokens = ids.new_empty((rows, k))
    scores = values.new_empty((rows, k))
    valid = ids.new_empty((rows, k), dtype=torch.bool)
    _finalize[(rows,)](
        ranked,
        order,
        ids,
        temp,
        sums,
        tokens,
        scores,
        valid,
        rows,
        w,
        stride,
        1,
        1,
        min(w, k),
        k,
        max(8, triton.next_power_of_2(k)),
        w,
        w,
        INVALID_LOGIT,
    )
    return tokens, scores, valid
