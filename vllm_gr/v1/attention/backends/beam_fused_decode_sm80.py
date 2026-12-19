# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""SM80 fused Beam decode over shared paged prefix KV and private suffix KV."""

import triton
import triton.language as tl


@triton.jit
def _private_token(pool, base, d, pos, mask, strides: tl.constexpr):
    return tl.load(
        pool + (base + pos * strides[3])[:, None] + d[None, :] * strides[4], mask, other=0
    ).to(tl.float32)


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

    # FA2 computes its prefix maximum in unscaled score units and fuses
    # the scale into exp2. For a non-positive scale the order changes, so
    # scale the scores before taking the maximum in that case.
    SOFTMAX_SCALE: tl.constexpr = SCALE if SCALE > 0 else 1.0
    LOG2_SCALE: tl.constexpr = SOFTMAX_SCALE * 1.4426950408889634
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
        elif BN == 2 * PAGE:
            # Only the second page can be absent in a partial tile.
            first_page = tl.load(page_table + (first // PAGE) * table_stride[1])
            second_page = tl.load(
                page_table + (first // PAGE + 1) * table_stride[1], first + PAGE < length, other=0
            )
            page = tl.where(tl.arange(0, BN) < PAGE, first_page, second_page)
        else:
            page = tl.load(page_table + (token // PAGE) * table_stride[1], valid_token, other=0)
        page = page.to(tl.int64)
        k_offset = page * pk_stride[0] + (token % PAGE) * pk_stride[1] + kv_head * pk_stride[2]
        v_offset = page * pv_stride[0] + (token % PAGE) * pv_stride[1] + kv_head * pv_stride[2]
        tile_mask = valid_token[:, None] & (d[None, :] < DIM)
        k = tl.load(PrefixK + k_offset[:, None] + d[None, :] * pk_stride[3], tile_mask, other=0)
        v = tl.load(PrefixV + v_offset[:, None] + d[None, :] * pv_stride[3], tile_mask, other=0)
        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        if SCALE <= 0:
            scores *= SCALE
        # Reverse traversal visits the only potentially partial tile first.
        if tile_index == 0:
            scores = tl.where(valid_token[None, :], scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, axis=1))
        old = tl.exp2((maximum - next_max) * LOG2_SCALE)
        weights = tl.exp2(tl.fma(scores, LOG2_SCALE, -(next_max * LOG2_SCALE)[:, None]))
        # Carry sixteen local sums across prefix tiles and combine them before the suffix.
        paired = tl.reshape(weights, (BM, BN // 32, 16, 2))
        tile_sums = tl.sum(tl.sum(paired, axis=3), axis=1)
        partial_sums = old[:, None] * partial_sums + tile_sums
        accumulator = tl.dot(weights.to(v.dtype), v, acc=old[:, None] * accumulator)
        maximum = next_max

    # Keep FA2's rounding boundary without materializing prefix state.
    # An empty prefix has zero numerator and log-mass -inf.
    prefix_sum = tl.sum(partial_sums, axis=1)
    has_prefix = prefix_sum > 0
    norm = tl.where(has_prefix, prefix_sum, 1.0)
    prefix = (accumulator * (1.0 / norm)[:, None]).to(q.dtype)
    prefix_lse = tl.fma(maximum, SOFTMAX_SCALE, tl.log(norm))

    # One beam owns each suffix history. A negative step contributes a
    # single zero entry. Masked beams contribute zeros for the live extent.
    step = tl.load(Step)
    live = valid_row & (step >= 0)
    if MASKED:
        live = live & tl.load(Active + beam * mask_stride, valid_row, other=False)
    suffix_mask = live[:, None] & (d[None, :] < DIM)
    k_base = SLOT.to(tl.int64) * sk_stride[0] + beam * sk_stride[1] + kv_head * sk_stride[2]
    v_base = SLOT.to(tl.int64) * sv_stride[0] + beam * sv_stride[1] + kv_head * sv_stride[2]
    extent = tl.minimum(tl.maximum(step, 0), CAPACITY - 1) + 1

    if CAPACITY <= 3:
        # Use one maximum across the short pool before casting any weight.
        # All lanes take the same branches on the replay-time step.
        suffix_max = tl.full((BM,), -float("inf"), tl.float32)
        private_scores = ()
        for pos in tl.static_range(CAPACITY):
            score = tl.full((BM,), -float("inf"), tl.float32)
            if extent > pos:
                key = _private_token(SuffixK, k_base, d, pos, suffix_mask, sk_stride)
                score = tl.sum(q.to(tl.float32) * key, axis=1)
                if SCALE <= 0:
                    score *= SCALE
            private_scores += (score,)
            suffix_max = tl.maximum(suffix_max, score)

        denominator = tl.full((BM,), 0, tl.float32)
        numerator = tl.full((BM, BD), 0, tl.float32)
        shift = -(suffix_max * LOG2_SCALE)
        for pos in tl.static_range(CAPACITY):
            if extent > pos:
                weight = tl.exp2(tl.fma(private_scores[pos], LOG2_SCALE, shift))
                denominator += weight
                # FA2 rounds the PV operand, but not the softmax denominator.
                coeff = weight.to(q.dtype).to(tl.float32)
                value = _private_token(SuffixV, v_base, d, pos, suffix_mask, sv_stride)
                numerator = tl.fma(value, coeff[:, None], numerator)

        suffix = (numerator * (1.0 / denominator)[:, None]).to(q.dtype).to(tl.float32)
        suffix_lse = tl.fma(suffix_max, SOFTMAX_SCALE, tl.log(denominator))
        log_max = tl.maximum(prefix_lse, suffix_lse)
        prefix_mass = tl.exp(prefix_lse - log_max)
        suffix_mass = tl.exp(suffix_lse - log_max)
        total = prefix_mass + suffix_mass
        prefix_weight = tl.div_rn(prefix_mass, total)
        suffix_weight = tl.div_rn(suffix_mass, total)
        output = tl.fma(
            prefix.to(tl.float32), prefix_weight[:, None], suffix * suffix_weight[:, None]
        )
    else:
        # Larger pools use the streaming FP32 merge.
        maximum = prefix_lse
        denominator = has_prefix.to(tl.float32)
        numerator = prefix.to(tl.float32)
        for pos in range(extent):
            key = _private_token(SuffixK, k_base, d, pos, suffix_mask, sk_stride)
            score = tl.sum(q.to(tl.float32) * key, axis=1) * SCALE
            next_max = tl.maximum(maximum, score)
            old = tl.exp(maximum - next_max)
            weight = tl.exp(score - next_max)
            denominator = old * denominator + weight
            value = _private_token(SuffixV, v_base, d, pos, suffix_mask, sv_stride)
            numerator = old[:, None] * numerator + weight[:, None] * value
            maximum = next_max
        output = numerator / denominator[:, None]

    out_offset = beam * out_stride[0] + head * out_stride[1]
    tl.store(Out + out_offset[:, None] + d[None, :] * out_stride[2], output, row_mask)
