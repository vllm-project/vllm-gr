# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""One-launch attention over a shared paged prefix and per-beam decode histories."""

import torch
import triton
import triton.language as tl

from vllm_gr.v1.attention.backends.cuda.beam_decode_tiles import BeamDecodeConfig


@triton.jit(do_not_specialize=["SLOT"])
def _fused_beam_decode_kernel(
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

    # Adjacent suffix columns hold two private positions for one beam. A query
    # tile can start partway through a GQA group when GROUP does not divide BM.
    # The suffix MMA can use a different Q layout. Reload here so its shared
    # allocation does not stay live throughout the prefix scan on SM80.
    suffix_q = tl.load(
        Q + q_offset[:, None] + d[None, :] * q_stride[2], row_mask, other=0, volatile=True
    )
    BEAMS: tl.constexpr = BM // GROUP if BM % GROUP == 0 else triton.cdiv(BM + GROUP - 1, GROUP)
    SUFFIX_N: tl.constexpr = max(16, triton.next_power_of_2(2 * BEAMS))
    col = tl.arange(0, SUFFIX_N)
    first_beam = tile * BM // GROUP
    col_beam = first_beam + col // 2
    same_beam = (row // GROUP)[:, None] == col_beam[None, :]
    pool_row = start.to(tl.int64) + col_beam
    valid_beam = (pool_row < end) & (col_beam <= (tile * BM + BM - 1) // GROUP)
    k_base = SLOT.to(tl.int64) * sk_stride[0] + pool_row * sk_stride[1] + kv_head * sk_stride[2]
    v_base = SLOT.to(tl.int64) * sv_stride[0] + pool_row * sv_stride[1] + kv_head * sv_stride[2]
    step = tl.load(Step)
    live = valid_beam & (step >= 0)
    if MASKED:
        live = live & tl.load(Active + pool_row * mask_stride, valid_beam, other=False)
    extent = tl.minimum(tl.maximum(step + 1, 1), CAPACITY)
    for first in range(0, extent, 2):
        token = first + col % 2
        load_suffix = (live & (token < extent))[:, None] & (d[None, :] < DIM)
        k = tl.load(
            SuffixK + (k_base + token * sk_stride[3])[:, None] + d[None, :] * sk_stride[4],
            load_suffix,
            other=0,
        )
        v = tl.load(
            SuffixV + (v_base + token * sv_stride[3])[:, None] + d[None, :] * sv_stride[4],
            load_suffix,
            other=0,
        )
        scores = tl.dot(suffix_q, tl.trans(k), out_dtype=tl.float32) * SCALE
        # Inactive beams still count their zero K/V tokens in the denominator.
        scores = tl.where(same_beam & (token < extent)[None, :], scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, axis=1))
        old = tl.exp(maximum - next_max)
        weights = tl.exp(scores - next_max[:, None])
        denominator = old * denominator + tl.sum(weights, axis=1)
        accumulator = tl.dot(weights.to(v.dtype), v, acc=old[:, None] * accumulator)
        maximum = next_max

    out_offset = beam * out_stride[0] + head * out_stride[1]
    tl.store(
        Out + out_offset[:, None] + d[None, :] * out_stride[2],
        accumulator / denominator[:, None],
        row_mask,
    )


def fused_beam_decode_attention_(
    *,
    output: torch.Tensor,
    query: torch.Tensor,
    prefix_key: torch.Tensor,
    prefix_value: torch.Tensor,
    prefix_block_table: torch.Tensor,
    prefix_lengths: torch.Tensor,
    cu_query: torch.Tensor,
    suffix_key: torch.Tensor,
    suffix_value: torch.Tensor,
    slot: int,
    decode_step: torch.Tensor,
    active_mask: torch.Tensor | None,
    beam_width: int,
    scale: float,
    config: BeamDecodeConfig,
) -> None:
    """Write one decode query per beam using the validated CUDA dispatch layout.

    Q and output are [requests * beam_width, query_heads, dim]. The prefix
    tensors are logical [page, token, kv_head, dim] views; suffix tensors are
    [slot, beam row, kv_head, step, dim] views. Per-request lengths, page IDs,
    row starts, step and mask are read on device on every replay.
    """
    _, heads, dim = query.shape
    _, page_size, kv_heads, _ = prefix_key.shape
    group = heads // kv_heads
    batch = prefix_lengths.shape[0]
    grid = (triton.cdiv(beam_width * group, config.block_m), kv_heads, batch)
    if config.fa_version == 3:
        from vllm_gr.v1.attention.backends.beam_fused_decode_sm90 import (
            _fused_beam_decode_sm90_kernel,
        )

        kernel = _fused_beam_decode_sm90_kernel
    else:
        kernel = _fused_beam_decode_kernel
    kernel[grid](
        query,
        prefix_key,
        prefix_value,
        prefix_block_table,
        prefix_lengths,
        cu_query,
        suffix_key,
        suffix_value,
        decode_step,
        active_mask,
        output,
        slot,
        query.stride(),
        prefix_key.stride(),
        prefix_value.stride(),
        prefix_block_table.stride(),
        prefix_lengths.stride(0),
        cu_query.stride(0),
        suffix_key.stride(),
        suffix_value.stride(),
        active_mask.stride(0) if active_mask is not None else 0,
        output.stride(),
        group,
        dim,
        page_size,
        suffix_key.shape[3],
        scale,
        active_mask is not None,
        config.block_m,
        config.block_n,
        max(16, triton.next_power_of_2(dim)),
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
