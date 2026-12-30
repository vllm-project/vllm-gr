# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bind a single request's Decode inputs directly from its device state."""

import triton
import triton.language as tl

# mypy: disable-error-code="misc,no-untyped-def"


@triton.jit(do_not_specialize=["step"])
def bind_single_decode(
    Rows,
    Initialized,
    Finished,
    Errors,
    Generated,
    Steps,
    Active,
    Tokens,
    Sequence,
    Positions,
    OutMask,
    OutTokens,
    OutPositions,
    OutStep,
    Prefix,
    Lengths,
    Offsets,
    step,
    ERROR: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    SEQ_ROW: tl.constexpr,
    SEQ_BEAM: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    PREFIX_ROW: tl.constexpr,
    COLS: tl.constexpr,
):
    # One program owns the error and step scalars and every output beam.
    row = tl.load(Rows)
    initialized = tl.load(Initialized + row)
    finished = tl.load(Finished + row)
    error = tl.load(Errors + row)
    wrong_step = (tl.load(Steps + row) != step) | (tl.load(Generated + row) != step + 1)
    mismatch = ~finished & (error == 0) & (~initialized | wrong_step)
    error = tl.where(mismatch, ERROR, error)
    running = initialized & ~finished & (error == 0)
    tl.store(Errors + row, error)
    tl.store(OutStep, tl.where(running, step, -1))

    beam = tl.arange(0, BLOCK)
    valid = beam < WIDTH
    source = row * WIDTH + beam
    live = running & tl.load(Active + source, valid, other=False)
    tl.store(OutMask + beam, live, valid)
    tl.store(OutTokens + beam, tl.load(Tokens + source, live, other=0), valid)
    tl.store(OutPositions + beam, tl.load(Positions + beam, live, other=0), valid)
    for col in tl.static_range(COLS):
        src = Sequence + row * SEQ_ROW + beam * SEQ_BEAM + col
        token = tl.load(src, live & (col <= step) & (col < SEQ_LEN), other=-1)
        tl.store(Prefix + beam * PREFIX_ROW + col, token, valid)

    # All beams of one request have the same physical suffix extent,
    # including pruned beams. No scan or intermediate tensor is needed.
    length = tl.where(running, step + 1, 1)
    tl.store(Lengths + beam, length, valid)
    tl.store(Offsets, 0)
    tl.store(Offsets + beam + 1, (beam + 1) * length, valid)
