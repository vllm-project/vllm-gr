# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""SM80 fused Beam decode over shared paged prefix KV and private suffix KV."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["SLOT"])
def _fused_beam_decode_sm80_kernel(
    Q,
    PrefixK,
    PrefixV,
    Table,
    Lengths,
    CuQ,
    SuffixK,
    SuffixV,
    Step,
    Active,
    Out,
    SLOT,
    q_stride: tl.constexpr,
    pk_stride: tl.constexpr,
    pv_stride: tl.constexpr,
    table_stride: tl.constexpr,
    length_stride: tl.constexpr,
    cu_stride: tl.constexpr,
    sk_stride: tl.constexpr,
    sv_stride: tl.constexpr,
    mask_stride: tl.constexpr,
    out_stride: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    CAPACITY: tl.constexpr,
    SCALE: tl.constexpr,
    MASKED: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    tile, kv_head, request = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tile * BM + tl.arange(0, BM)
    head = kv_head * GROUP + row % GROUP
    start = tl.load(CuQ + request * cu_stride)
    end = tl.load(CuQ + (request + 1) * cu_stride)
    beam = start.to(tl.int64) + row // GROUP
    valid_row = beam < end
    d = tl.arange(0, BD)
    row_mask = valid_row[:, None] & (d[None, :] < DIM)
    q_offset = beam * q_stride[0] + head * q_stride[1]
    q = tl.load(Q + q_offset[:, None] + d[None, :] * q_stride[2], row_mask, other=0)

    maximum = tl.full((BM,), -float("inf"), tl.float32)
    partial_sums = tl.full((BM, 16), 0, tl.float32)
    accumulator = tl.full((BM, BD), 0, tl.float32)
    length = tl.load(Lengths + request * length_stride)
    page_table = Table + request.to(tl.int64) * table_stride[0]
    for tile_index in range(tl.cdiv(length, BN)):
        first = (tl.cdiv(length, BN) - 1 - tile_index) * BN
        token = first + tl.arange(0, BN)
        valid_token = token < length
        if PAGE % BN == 0:
            # The entire tile belongs to one page, even on the ragged last tile.
            page = tl.load(page_table + (first // PAGE) * table_stride[1])
        else:
            page = tl.load(page_table + (token // PAGE) * table_stride[1], valid_token, other=0)
        page = page.to(tl.int64)
        k_offset = page * pk_stride[0] + (token % PAGE) * pk_stride[1] + kv_head * pk_stride[2]
        v_offset = page * pv_stride[0] + (token % PAGE) * pv_stride[1] + kv_head * pv_stride[2]
        tile_mask = valid_token[:, None] & (d[None, :] < DIM)
        k = tl.load(PrefixK + k_offset[:, None] + d[None, :] * pk_stride[3], tile_mask, other=0)
        v = tl.load(PrefixV + v_offset[:, None] + d[None, :] * pv_stride[3], tile_mask, other=0)
        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
        scores = tl.where(valid_token[None, :], scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, axis=1))
        old = tl.exp(maximum - next_max)
        weights = tl.exp(scores - next_max[:, None])
        # Carry sixteen local sums across prefix tiles and combine them before the suffix.
        paired = tl.reshape(weights, (BM, BN // 32, 16, 2))
        tile_sums = tl.sum(tl.sum(paired, axis=3), axis=1)
        partial_sums = old[:, None] * partial_sums + tile_sums
        accumulator = tl.dot(weights.to(v.dtype), v, acc=old[:, None] * accumulator)
        maximum = next_max

    denominator = tl.sum(partial_sums, axis=1)

    # Suffix tokens belong to just one beam. Keep the row's QK and PV
    # reductions in FP32 instead of multiplying a cross-beam score tile,
    # masking it, then rounding the surviving probabilities to the KV dtype.
    step = tl.load(Step)
    live = valid_row & (step >= 0)
    if MASKED:
        live = live & tl.load(Active + beam * mask_stride, valid_row, other=False)
    suffix_mask = live[:, None] & (d[None, :] < DIM)
    k_base = SLOT.to(tl.int64) * sk_stride[0] + beam * sk_stride[1] + kv_head * sk_stride[2]
    v_base = SLOT.to(tl.int64) * sv_stride[0] + beam * sv_stride[1] + kv_head * sv_stride[2]
    # A negative step still contributes a single zero K/V, as do inactive
    # rows for every live position. Neither may read the actual pool.
    extent = tl.minimum(tl.maximum(step, 0), CAPACITY - 1) + 1
    for token_index in range(extent):
        k = tl.load(
            SuffixK + (k_base + token_index * sk_stride[3])[:, None] + d[None, :] * sk_stride[4],
            suffix_mask,
            other=0,
        ).to(tl.float32)
        score = tl.sum(q.to(tl.float32) * k, axis=1) * SCALE
        next_max = tl.maximum(maximum, score)
        old = tl.exp(maximum - next_max)
        weight = tl.exp(score - next_max)
        denominator = old * denominator + weight
        v = tl.load(
            SuffixV + (v_base + token_index * sv_stride[3])[:, None] + d[None, :] * sv_stride[4],
            suffix_mask,
            other=0,
        ).to(tl.float32)
        accumulator = old[:, None] * accumulator + weight[:, None] * v
        maximum = next_max

    out_offset = beam * out_stride[0] + head * out_stride[1]
    tl.store(
        Out + out_offset[:, None] + d[None, :] * out_stride[2],
        accumulator / denominator[:, None],
        row_mask,
    )
