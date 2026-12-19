# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-launch Beam decode with paged cp.async loads and Hopper WGMMA."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.extra import libdevice
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy,
    fence_async_shared,
    warpgroup_mma,
)


@gluon.jit
def _copy_prefix_tile(
    PrefixK,
    PrefixV,
    table,
    k_smem,
    v_smem,
    first,
    length,
    kv_head,
    pk_stride: gl.constexpr,
    pv_stride: gl.constexpr,
    table_stride: gl.constexpr,
    PAGE: gl.constexpr,
    BN: gl.constexpr,
    BD: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    token = first + gl.arange(0, BN, layout=gl.constexpr(gl.SliceLayout(1, LAYOUT)))
    d = gl.arange(0, BD, layout=gl.constexpr(gl.SliceLayout(0, LAYOUT)))
    valid = token < length
    page = gl.load(table + (token // PAGE) * table_stride, valid, other=0).to(gl.int64)
    k_offset = page * pk_stride[0] + (token % PAGE) * pk_stride[1] + kv_head * pk_stride[2]
    v_offset = page * pv_stride[0] + (token % PAGE) * pv_stride[1] + kv_head * pv_stride[2]
    async_copy.async_copy_global_to_shared(
        k_smem, PrefixK + k_offset[:, None] + d[None, :], valid[:, None]
    )
    async_copy.async_copy_global_to_shared(
        v_smem, PrefixV + v_offset[:, None] + d[None, :], valid[:, None]
    )
    async_copy.commit_group()


@gluon.jit
def _private_token(Pool, base, d, token, live, strides: gl.constexpr):
    return gl.load(
        Pool + (base + token * strides[3])[:, None] + d[None, :] * strides[4],
        live[:, None],
        other=0,
    ).to(gl.float32)


@gluon.jit
def _private_dot(query, key, scale: gl.constexpr):
    score = gl.sum(query.to(gl.float32) * key, 1)
    if scale <= 0:
        score *= scale
    return score


@gluon.jit
def _prefix_span(Lengths, tiles, stride: gl.constexpr, SCHEDULE: gl.constexpr, BN: gl.constexpr):
    # Bound the work per region using the packed-query grid and the live
    # length histogram. Only scalar lengths are shared across requests.
    total = 0
    for request in gl.static_range(SCHEDULE[0]):
        total += gl.cdiv(gl.load(Lengths + request * stride), BN)
    # The varlen FA3 scheduler allows 10% headroom when dividing KV tiles.
    budget = gl.maximum(gl.cdiv(total * SCHEDULE[1] * 11, SCHEDULE[2] * 10), 1)
    groups = gl.maximum(gl.minimum(gl.cdiv(tiles, budget), SCHEDULE[3]), 1)
    return gl.maximum(gl.cdiv(tiles, groups), 1)


@gluon.jit
def _prefix_state(acc, maximum, denominator, scale: gl.constexpr):
    norm = gl.where(denominator > 0, denominator, 1.0)
    # An empty prefix has a zero accumulator and -inf maximum.
    return acc * (1.0 / norm)[:, None], gl.fma(maximum, scale, libdevice.fast_logf(norm))


@gluon.jit
def _combine_prefix(current, lse, saved, saved_lse):
    # Only nonempty regions reach this merge. Keep all partial outputs in
    # FP32 until the complete prefix is normalized.
    maximum = gl.maximum(lse, saved_lse)
    a = gl.exp(lse - maximum)
    b = gl.exp(saved_lse - maximum)
    norm = a + b
    inv = 1.0 / norm
    result = gl.fma(current, (a * inv)[:, None], saved * (b * inv)[:, None])
    return result, maximum + libdevice.fast_logf(norm)


@gluon.jit(do_not_specialize=["SLOT"])
def _fused_beam_decode_sm90_kernel(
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
    q_stride: gl.constexpr,
    pk_stride: gl.constexpr,
    pv_stride: gl.constexpr,
    table_stride: gl.constexpr,
    length_stride: gl.constexpr,
    cu_stride: gl.constexpr,
    sk_stride: gl.constexpr,
    sv_stride: gl.constexpr,
    mask_stride: gl.constexpr,
    out_stride: gl.constexpr,
    GROUP: gl.constexpr,
    DIM: gl.constexpr,
    PAGE: gl.constexpr,
    CAPACITY: gl.constexpr,
    SCALE: gl.constexpr,
    MASKED: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BD: gl.constexpr,
    SCHEDULE: gl.constexpr,
):
    gl.static_assert(BM == 64 and BN == 128 and DIM == BD and BD == 128)
    gl.static_assert(pk_stride[3] == 1 and pv_stride[3] == 1)
    COPY: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    MMA: gl.constexpr = gl.NVMMADistributedLayout([3, 0], [4, 1], [16, 128, 16])
    LHS: gl.constexpr = gl.DotOperandLayout(0, MMA, 2)
    SMEM: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)

    tile, kv_head, request = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    row = tile * BM + gl.arange(0, BM, layout=gl.constexpr(gl.SliceLayout(1, COPY)))
    d = gl.arange(0, BD, layout=gl.constexpr(gl.SliceLayout(0, COPY)))
    start = gl.load(CuQ + request * cu_stride)
    end = gl.load(CuQ + (request + 1) * cu_stride)
    beam = start.to(gl.int64) + row // GROUP
    head = kv_head * GROUP + row % GROUP
    valid_row = beam < end
    q_offset = beam * q_stride[0] + head * q_stride[1]
    q = gl.load(Q + q_offset[:, None] + d[None, :] * q_stride[2], valid_row[:, None], other=0)
    q_mma = gl.convert_layout(q, LHS)

    # The two slots hold whole K/V tiles. The eight pages that supply a tile
    # (for PAGE=16) can have unrelated physical IDs.
    k_buf = gl.allocate_shared_memory(gl.bfloat16, [2, BN, BD], layout=SMEM)
    v_buf = gl.allocate_shared_memory(gl.bfloat16, [2, BN, BD], layout=SMEM)
    length = gl.load(Lengths + request * length_stride)
    table = Table + request.to(gl.int64) * table_stride[0]
    tiles = gl.cdiv(length, BN)
    if tiles > 0:
        _copy_prefix_tile(
            PrefixK,
            PrefixV,
            table,
            k_buf.index(0),
            v_buf.index(0),
            (tiles - 1) * BN,
            length,
            kv_head,
            pk_stride,
            pv_stride,
            table_stride[1],
            PAGE,
            BN,
            BD,
            COPY,
        )

    max_row = gl.full([BM], -float("inf"), gl.float32, layout=gl.constexpr(gl.SliceLayout(1, MMA)))
    sum_row = gl.full([BM], 0, gl.float32, layout=gl.constexpr(gl.SliceLayout(1, MMA)))
    acc = gl.full([BM, BD], 0, gl.float32, layout=MMA)
    zero = gl.full([BM, BN], 0, gl.float32, layout=MMA)
    column = gl.arange(0, BN, layout=gl.constexpr(gl.SliceLayout(0, MMA)))
    # Keep unscaled row maxima, as in paged FA3. Non-positive custom
    # scales are applied before the max so the ordering stays correct.
    SOFTMAX_SCALE: gl.constexpr = SCALE if SCALE > 0 else 1.0
    LOG2_SCALE: gl.constexpr = SOFTMAX_SCALE * 1.4426950408889634
    if SCHEDULE[3] > 1:
        span = _prefix_span(Lengths, tiles, length_stride, SCHEDULE, BN)
        last_start = (gl.maximum(tiles, 1) - 1) // span * span
        boundary = last_start
        saved_lse = max_row
        # One 32 KiB slot per CTA, reused across all completed regions.
        PARTIAL: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 8, [1, 0])
        saved_output = gl.allocate_shared_memory(gl.float32, [BM, BD], layout=PARTIAL)
    for i in range(tiles):
        first = (tiles - 1 - i) * BN
        current = i % 2
        async_copy.wait_group(0)
        gl.barrier()
        fence_async_shared()
        # Current is ready. Enqueue the next tile in the other slot before
        # computing this tile. Synchronous WGMMA waits before reusing a slot.
        if i + 1 < tiles:
            other = 1 - current
            _copy_prefix_tile(
                PrefixK,
                PrefixV,
                table,
                k_buf.index(other),
                v_buf.index(other),
                first - BN,
                length,
                kv_head,
                pk_stride,
                pv_stride,
                table_stride[1],
                PAGE,
                BN,
                BD,
                COPY,
            )
        scores = warpgroup_mma(q_mma, k_buf.index(current).permute((1, 0)), zero, use_acc=False)
        if SCALE <= 0:
            scores *= SCALE
        # Only the first tile of the reverse scan can be partial.
        if i == 0:
            scores = gl.where(first + column[None, :] < length, scores, -float("inf"))
        new_max = gl.maximum(max_row, gl.max(scores, 1))
        old = gl.exp2((max_row - new_max) * LOG2_SCALE)
        weights = gl.exp2(gl.fma(scores, LOG2_SCALE, -(new_max * LOG2_SCALE)[:, None]))
        sum_row = old * sum_row + gl.sum(weights, 1)
        p = gl.convert_layout(weights.to(gl.bfloat16), LHS)
        acc = warpgroup_mma(p, v_buf.index(current), acc * old[:, None])
        max_row = new_max
        if SCHEDULE[3] > 1:
            if (boundary > 0) & (first == boundary * BN):
                part, part_lse = _prefix_state(acc, max_row, sum_row, SOFTMAX_SCALE)
                if boundary < last_start:
                    part, part_lse = _combine_prefix(
                        part, part_lse, saved_output.load(MMA), saved_lse
                    )
                # The next iteration's CTA barrier precedes any later read,
                # including the final merge. A boundary reads and overwrites
                # the same per-lane elements in MMA layout.
                saved_output.store(part)
                saved_lse = part_lse
                boundary -= span
                max_row = gl.full(
                    [BM], -float("inf"), gl.float32, layout=gl.constexpr(gl.SliceLayout(1, MMA))
                )
                sum_row = gl.full([BM], 0, gl.float32, layout=gl.constexpr(gl.SliceLayout(1, MMA)))
                acc = gl.full([BM, BD], 0, gl.float32, layout=MMA)

    prefix_output, prefix_lse = _prefix_state(acc, max_row, sum_row, SOFTMAX_SCALE)
    if SCHEDULE[3] > 1:
        if last_start > 0:
            prefix_output, prefix_lse = _combine_prefix(
                prefix_output, prefix_lse, saved_output.load(MMA), saved_lse
            )
    prefix_output = prefix_output.to(gl.bfloat16)

    # Each warp keeps its 16 prefix rows. A lane owns both GQA heads of
    # one beam, so their K/V addresses coincide. Four lanes reduce each dot.
    gl.static_assert(GROUP == 2)
    SUFFIX: gl.constexpr = gl.BlockedLayout([GROUP, 8], [8, 4], [4, 1], [1, 0])
    ROW: gl.constexpr = gl.SliceLayout(1, SUFFIX)
    suffix_q = gl.convert_layout(q_mma, SUFFIX)
    prefix = gl.convert_layout(prefix_output, SUFFIX)
    prefix_log_mass = gl.convert_layout(prefix_lse, ROW)

    suffix_row = tile * BM + gl.arange(0, BM, layout=ROW)
    suffix_d = gl.arange(0, BD, layout=gl.constexpr(gl.SliceLayout(0, SUFFIX)))
    suffix_beam = start.to(gl.int64) + suffix_row // GROUP
    valid = suffix_beam < end
    k_base = SLOT.to(gl.int64) * sk_stride[0] + suffix_beam * sk_stride[1] + kv_head * sk_stride[2]
    v_base = SLOT.to(gl.int64) * sv_stride[0] + suffix_beam * sv_stride[1] + kv_head * sv_stride[2]
    step = gl.load(Step)
    live = valid & (step >= 0)
    if MASKED:
        live = live & gl.load(Active + suffix_beam * mask_stride, valid, other=False)
    # An inactive beam contributes zero K/V at every live position. A
    # negative step contributes one such position, including for empty prompts.
    extent = gl.minimum(gl.maximum(step, 0), CAPACITY - 1) + 1
    if CAPACITY <= 3:
        # Match the short-pool merge. Keep only one score per private token.
        # The branch on the device step is uniform across the CTA.
        k0 = _private_token(SuffixK, k_base, suffix_d, 0, live, sk_stride)
        score0 = _private_dot(suffix_q, k0, SCALE)
        maximum = score0
        if CAPACITY > 1:
            score1 = gl.full([BM], -float("inf"), gl.float32, layout=ROW)
            if extent > 1:
                k1 = _private_token(SuffixK, k_base, suffix_d, 1, live, sk_stride)
                score1 = _private_dot(suffix_q, k1, SCALE)
                maximum = gl.maximum(maximum, score1)
        if CAPACITY == 3:
            score2 = gl.full([BM], -float("inf"), gl.float32, layout=ROW)
            if extent > 2:
                k2 = _private_token(SuffixK, k_base, suffix_d, 2, live, sk_stride)
                score2 = _private_dot(suffix_q, k2, SCALE)
                maximum = gl.maximum(maximum, score2)

        # One token normalizes to V. Keep the FMA residual in its log mass
        # so the final prefix/suffix weights follow native CUDA.
        shift = -(maximum * LOG2_SCALE)
        p0 = gl.exp2(gl.fma(score0, LOG2_SCALE, shift))
        normalizer = p0
        suffix = _private_token(SuffixV, v_base, suffix_d, 0, live, sv_stride)
        if CAPACITY > 1:
            if extent > 1:
                # The normalizer uses FP32 probabilities. Only the V products
                # see BF16 weights, and their sum is accumulated in FP32.
                p1 = gl.exp2(gl.fma(score1, LOG2_SCALE, shift))
                normalizer += p1
                weighted = suffix * p0.to(gl.bfloat16).to(gl.float32)[:, None]
                v1 = _private_token(SuffixV, v_base, suffix_d, 1, live, sv_stride)
                weighted = gl.fma(v1, p1.to(gl.bfloat16).to(gl.float32)[:, None], weighted)
                if CAPACITY == 3:
                    if extent > 2:
                        p2 = gl.exp2(gl.fma(score2, LOG2_SCALE, shift))
                        normalizer += p2
                        v2 = _private_token(SuffixV, v_base, suffix_d, 2, live, sv_stride)
                        weighted = gl.fma(v2, p2.to(gl.bfloat16).to(gl.float32)[:, None], weighted)
                suffix = (weighted * (1.0 / normalizer)[:, None]).to(gl.bfloat16).to(gl.float32)

        suffix_lse = gl.fma(maximum, SOFTMAX_SCALE, libdevice.fast_logf(normalizer))
        maximum_lse = gl.maximum(prefix_log_mass, suffix_lse)
        prefix_mass = libdevice.exp(prefix_log_mass - maximum_lse)
        suffix_mass = libdevice.exp(suffix_lse - maximum_lse)
        total_mass = prefix_mass + suffix_mass
        prefix_weight = libdevice.div_rn(prefix_mass, total_mass)
        suffix_weight = libdevice.div_rn(suffix_mass, total_mass)
        out = gl.fma(
            prefix.to(gl.float32),
            prefix_weight[:, None],
            suffix * suffix_weight[:, None],
        )
    else:
        # Larger pools use the native streaming merge in FP32.
        maximum = prefix_log_mass
        denominator = (maximum != -float("inf")).to(gl.float32)
        numerator = prefix.to(gl.float32)
        for token in range(extent):
            k = _private_token(SuffixK, k_base, suffix_d, token, live, sk_stride)
            score = gl.sum(suffix_q.to(gl.float32) * k, 1) * SCALE
            next_max = gl.maximum(maximum, score)
            rescale = gl.exp(maximum - next_max)
            weight = gl.exp(score - next_max)
            denominator = denominator * rescale + weight
            v = _private_token(SuffixV, v_base, suffix_d, token, live, sv_stride)
            numerator = numerator * rescale[:, None] + v * weight[:, None]
            maximum = next_max
        out = numerator / denominator[:, None]

    suffix_head = kv_head * GROUP + suffix_row % GROUP
    offset = suffix_beam * out_stride[0] + suffix_head * out_stride[1]
    gl.store(Out + offset[:, None] + suffix_d[None, :] * out_stride[2], out, valid[:, None])
