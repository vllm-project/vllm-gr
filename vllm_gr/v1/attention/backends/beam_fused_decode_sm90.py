# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-launch Beam decode with paged cp.async loads and Hopper WGMMA."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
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
        scores = gl.where(first + column[None, :] < length, scores * SCALE, -float("inf"))
        new_max = gl.maximum(max_row, gl.max(scores, 1))
        old = gl.exp(max_row - new_max)
        weights = gl.exp(scores - new_max[:, None])
        sum_row = old * sum_row + gl.sum(weights, 1)
        p = gl.convert_layout(weights.to(gl.bfloat16), LHS)
        acc = warpgroup_mma(p, v_buf.index(current), acc * old[:, None])
        max_row = new_max

    # A suffix tile packs two private tokens per beam in adjacent columns. The
    # GQA rows reuse the same K/V loads; the diagonal mask isolates histories.
    gl.static_assert(GROUP == 2)
    SUFFIX_N: gl.constexpr = BM // GROUP * 2
    SUFFIX_MMA: gl.constexpr = gl.NVMMADistributedLayout([3, 0], [4, 1], [16, SUFFIX_N, 16])
    suffix_q = gl.convert_layout(q_mma, gl.constexpr(gl.DotOperandLayout(0, SUFFIX_MMA, 2)))
    zero_scores = gl.full([BM, SUFFIX_N], 0, gl.float32, layout=SUFFIX_MMA)
    suffix_row = gl.arange(0, BM, layout=gl.constexpr(gl.SliceLayout(1, SUFFIX_MMA)))
    suffix_col = gl.arange(0, SUFFIX_N, layout=gl.constexpr(gl.SliceLayout(0, SUFFIX_MMA)))
    same_beam = (suffix_row // GROUP)[:, None] == (suffix_col // 2)[None, :]
    pos = gl.arange(0, SUFFIX_N, layout=gl.constexpr(gl.SliceLayout(1, COPY)))
    suffix_beam = start.to(gl.int64) + tile * (BM // GROUP) + pos // 2
    k_base = SLOT.to(gl.int64) * sk_stride[0] + suffix_beam * sk_stride[1] + kv_head * sk_stride[2]
    v_base = SLOT.to(gl.int64) * sv_stride[0] + suffix_beam * sv_stride[1] + kv_head * sv_stride[2]
    step = gl.load(Step)
    live = (suffix_beam < end) & (step >= 0)
    if MASKED:
        live = live & gl.load(Active + suffix_beam * mask_stride, suffix_beam < end, other=False)
    extent = gl.minimum(gl.maximum(step + 1, 1), CAPACITY)
    for first in range(0, extent, 2):
        token = first + pos % 2
        load_mask = (live & (token < extent))[:, None]
        k = gl.load(
            SuffixK + (k_base + token * sk_stride[3])[:, None] + d[None, :] * sk_stride[4],
            load_mask,
            other=0,
        )
        v = gl.load(
            SuffixV + (v_base + token * sv_stride[3])[:, None] + d[None, :] * sv_stride[4],
            load_mask,
            other=0,
        )
        k_tile = gl.allocate_shared_memory(gl.bfloat16, [SUFFIX_N, BD], layout=SMEM, value=k)
        v_tile = gl.allocate_shared_memory(gl.bfloat16, [SUFFIX_N, BD], layout=SMEM, value=v)
        gl.barrier()
        fence_async_shared()
        scores = warpgroup_mma(suffix_q, k_tile.permute((1, 0)), zero_scores, use_acc=False)
        # Inactive beams retain zero-valued K/V and count in the denominator.
        valid_score = same_beam & (first + suffix_col % 2 < extent)[None, :]
        scores = gl.where(valid_score, scores * SCALE, -float("inf"))
        row_layout: gl.constexpr = gl.SliceLayout(1, MMA)
        tile_max = gl.convert_layout(gl.max(scores, 1), row_layout)
        new_max = gl.maximum(max_row, tile_max)
        old = gl.exp(max_row - new_max)
        max_for_scores = gl.convert_layout(new_max, gl.constexpr(gl.SliceLayout(1, SUFFIX_MMA)))
        weights = gl.exp(scores - max_for_scores[:, None])
        sum_row = sum_row * old + gl.convert_layout(gl.sum(weights, 1), row_layout)
        p = gl.convert_layout(weights.to(gl.bfloat16), LHS)
        acc = warpgroup_mma(p, v_tile, acc * old[:, None])
        max_row = new_max

    out = gl.convert_layout(acc / sum_row[:, None], COPY)
    offset = beam * out_stride[0] + head * out_stride[1]
    gl.store(Out + offset[:, None] + d[None, :] * out_stride[2], out, valid_row[:, None])
