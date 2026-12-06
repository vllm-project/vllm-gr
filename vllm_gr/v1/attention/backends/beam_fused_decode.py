# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""One-launch attention over a shared paged prefix and per-beam decode histories."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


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
    DEFER_DENOMINATOR: tl.constexpr,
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
    if DEFER_DENOMINATOR:
        partial_sums = tl.full((BM, 16), 0, tl.float32)
    else:
        denominator = tl.full((BM,), 0, tl.float32)
    accumulator = tl.full((BM, BD), 0, tl.float32)
    length = tl.load(Lengths + request * length_stride)
    page_table = Table + request.to(tl.int64) * table_stride[0]
    for first in range(0, length, BN):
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
        if DEFER_DENOMINATOR:
            # Adjacent column pairs share an MMA lane. Carry one local sum
            # per contributing lane across the four token-axis warps.
            paired = tl.reshape(weights, (BM, BN // 32, 16, 2))
            tile_sums = tl.sum(tl.sum(paired, axis=3), axis=1)
            partial_sums = old[:, None] * partial_sums + tile_sums
        else:
            denominator = old * denominator + tl.sum(weights, axis=1)
        accumulator = tl.dot(weights.to(v.dtype), v, acc=old[:, None] * accumulator)
        maximum = next_max

    if DEFER_DENOMINATOR:
        denominator = tl.sum(partial_sums, axis=1)

    # The batch view flattens requests into beam rows at slot zero. Single
    # sessions use the same row indexing relative to their own pool slot.
    k_base = SLOT.to(tl.int64) * sk_stride[0] + beam * sk_stride[1] + kv_head * sk_stride[2]
    v_base = SLOT.to(tl.int64) * sv_stride[0] + beam * sv_stride[1] + kv_head * sv_stride[2]
    step = tl.load(Step)
    live = valid_row & (step >= 0)
    if MASKED:
        live = live & tl.load(Active + beam * mask_stride, valid_row, other=False)
    load_suffix = live[:, None] & (d[None, :] < DIM)
    extent = tl.minimum(tl.maximum(step + 1, 1), CAPACITY)
    q_float = q.to(tl.float32)
    for t in range(extent):
        k = tl.load(
            SuffixK + k_base[:, None] + t * sk_stride[3] + d[None, :] * sk_stride[4],
            load_suffix,
            other=0,
        ).to(tl.float32)
        v = tl.load(
            SuffixV + v_base[:, None] + t * sv_stride[3] + d[None, :] * sv_stride[4],
            load_suffix,
            other=0,
        ).to(tl.float32)
        # Inactive rows retain the same number of zero K/V tokens: their scores
        # still contribute to the denominator, as in the packed baseline.
        score = tl.sum(q_float * k, axis=1) * SCALE
        next_max = tl.maximum(maximum, score)
        old = tl.exp(maximum - next_max)
        weight = tl.exp(score - next_max)
        denominator = old * denominator + weight
        accumulator = old[:, None] * accumulator + weight[:, None] * v
        maximum = next_max

    out_offset = beam * out_stride[0] + head * out_stride[1]
    tl.store(
        Out + out_offset[:, None] + d[None, :] * out_stride[2],
        accumulator / denominator[:, None],
        row_mask,
    )


@lru_cache(maxsize=128)
def _launch_config(
    device: torch.device,
    dtype: torch.dtype,
    batch: int,
    width: int,
    heads: int,
    kv_heads: int,
    dim: int,
    page_size: int,
) -> tuple[int, int, int]:
    # On a full A100, widen the prefix tile and overlap successive KV loads.
    if (batch, width, heads, kv_heads, dim, page_size) == (
        2,
        128,
        16,
        8,
        128,
        16,
    ) and dtype == torch.bfloat16:
        props = torch.cuda.get_device_properties(device)
        if (props.major, props.minor, props.multi_processor_count) == (8, 0, 108):
            return 32, 128, 2

    # RTX 5090 graph sweeps at 128- and 1024-token prefixes favor wider
    # token tiles. The four-request, D=128 case also benefits from more rows.
    if (
        (width, heads, kv_heads, page_size) == (128, 16, 8, 16)
        and dtype == torch.bfloat16
        and batch in (1, 4)
        and dim in (64, 128)
        and torch.cuda.get_device_capability(device) == (12, 0)
    ):
        return (32, 64, 1) if batch == 4 and dim == 128 else (16, 128, 1)
    return 16, 16 if page_size <= 16 else 32, 1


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
    wide_tile: bool = False,
    defer_denominator: bool = False,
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
    if wide_tile or defer_denominator:
        block_m, block_n, num_stages = 32, 128, 2
    else:
        block_m, block_n, num_stages = _launch_config(
            query.device, query.dtype, batch, beam_width, heads, kv_heads, dim, page_size
        )
    grid = (triton.cdiv(beam_width * group, block_m), kv_heads, batch)
    _fused_beam_decode_kernel[grid](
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
        block_m,
        block_n,
        max(16, triton.next_power_of_2(dim)),
        defer_denominator,
        num_warps=4,
        num_stages=num_stages,
    )
