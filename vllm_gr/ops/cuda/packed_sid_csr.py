# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Fixed-shape GPU construction of the seven multi-Trie CSR arrays."""

import torch
import triton
import triton.language as tl

# Triton JIT functions intentionally use its untyped DSL values.
# mypy: disable-error-code="misc,no-untyped-def"


@triton.jit
def _pack(values, offsets, lookup, keys, B: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < tl.load(offsets + B)
    root = tl.full((BLOCK,), 0, tl.int64)
    for r in tl.static_range(1, B):
        root += (i >= tl.load(offsets + r)).to(tl.int64)
    # Up to 32 roots and three 18-bit token IDs fit in a signed sort key.
    # Admission has validated the codes. Mask padding before indexing the LUT.
    key = root
    for stage in tl.static_range(3):
        code = tl.load(values + 3 * i + stage, mask=live, other=0)
        valid = live & (code >= 0) & (code < 8192)
        token = tl.load(lookup + stage * 8192 + code, mask=valid, other=-1)
        key = (key << 18) | tl.maximum(token, 0).to(tl.int64)
    tl.store(keys + i, tl.where(live, key, 0x7FFFFFFFFFFFFFFF))


@triton.jit
def _boundaries(keys, flags, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(keys + i)
    prev = tl.load(keys + i - 1, mask=i > 0, other=-1)
    live = key != 0x7FFFFFFFFFFFFFFF
    # The root participates in every comparison, even for identical paths.
    change = key ^ prev
    tl.store(flags + i, live & ((change >> 36) != 0))
    tl.store(flags + N + i, live & ((change >> 18) != 0))
    tl.store(flags + 2 * N + i, live & (change != 0))


@triton.jit
def _emit(
    keys,
    flags,
    ranks,
    root_counts,
    first,
    row_counts,
    second,
    pairs,
    ends,
    third,
    V: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(keys + i)
    root = (key >> 54).to(tl.int32)
    a = ((key >> 36) & 0x3FFFF).to(tl.int32)
    b = ((key >> 18) & 0x3FFFF).to(tl.int32)
    c = (key & 0x3FFFF).to(tl.int32)
    row = root * V + a
    f = tl.load(flags + i) != 0
    p = tl.load(flags + N + i) != 0
    t = tl.load(flags + 2 * N + i) != 0
    ia = tl.load(ranks + i) - 1
    ip = tl.load(ranks + N + i) - 1
    it = tl.load(ranks + 2 * N + i) - 1
    tl.store(first + ia, a, mask=f)
    tl.atomic_add(root_counts + root + 1, 1, mask=f)
    tl.store(second + ip, b, mask=p)
    tl.store(pairs + ip, row.to(tl.int64) * V + b, mask=p)
    tl.atomic_add(row_counts + row + 1, 1, mask=p)
    tl.store(ends + ip, it, mask=p)
    tl.store(third + it, c, mask=t)
    # Ranks stay constant across the unused bucket tail.
    if tl.program_id(0) == 0:
        tl.store(ends + tl.load(ranks + 2 * N - 1), tl.load(ranks + 3 * N - 1))


def build_csr(
    values: torch.Tensor,
    offsets: torch.Tensor,
    lookup: torch.Tensor,
    vocab: int,
    arrays: tuple[torch.Tensor, ...],
) -> None:
    """All shapes are bucket constants. Capture owns the intermediate storage."""
    roots, first, rows, second, pairs, ends, third = arrays
    n = values.size(0)
    block = 256
    grid = (n // block,)
    keys = torch.empty_like(pairs)
    flags = values.new_empty((3, n))
    # Binary search traverses capacity. Overwrite stale keys on each replay.
    pairs.fill_(0x7FFFFFFFFFFFFFFF)
    roots.zero_()
    rows.zero_()
    _pack[grid](values, offsets, lookup, keys, offsets.numel() - 1, block)
    ordered = torch.sort(keys).values
    _boundaries[grid](ordered, flags, n, block)
    ranks = flags.cumsum(1, dtype=torch.int32)
    _emit[grid](
        ordered,
        flags,
        ranks,
        roots,
        first,
        rows,
        second,
        pairs,
        ends,
        third,
        vocab,
        n,
        block,
    )
    roots.cumsum_(0)
    rows.cumsum_(0)
