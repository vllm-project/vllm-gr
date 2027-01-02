# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Pack the shared prompt and private two-step suffix directly into FIA inputs."""

import torch
import triton
import triton.language as tl

from .attention import can_pack_gqa_cache


@triton.jit
def _pack_gqa_kv(
    pages_k,
    pages_v,
    table,
    bank_k,
    bank_v,
    key,
    value,
    out_k,
    out_v,
    num_pages: tl.constexpr,
    prefix_tiles: tl.constexpr,
    step: tl.constexpr,
    stride_k: tl.constexpr,
    stride_v: tl.constexpr,
    tile: tl.constexpr,
):
    # Cache pages store 128 tokens. Each token holds two 256-wide KV heads.
    token_size: tl.constexpr = 2 * 256
    page_size: tl.constexpr = 128 * token_size
    beam_size: tl.constexpr = 2 * token_size
    pid = tl.program_id(0)
    if pid < prefix_tiles:
        # Read the live block ID on each replay. No intermediate gathered prefix.
        per_page = page_size // tile
        page = tl.load(table + pid // per_page)
        col = tl.arange(0, tile)
        prefix_dst = pid * tile + col
        if (page >= 0) & (page < num_pages):
            src = page * page_size + (pid % per_page) * tile + col
            tl.store(out_k + prefix_dst, tl.load(pages_k + src))
            tl.store(out_v + prefix_dst, tl.load(pages_v + src))
        else:
            # Never dereference a stale page or leak another request's data.
            invalid = tl.full((tile,), float("nan"), tl.bfloat16)
            tl.store(out_k + prefix_dst, invalid)
            tl.store(out_v + prefix_dst, invalid)
    else:
        # The bank is [beam, head, step, dim], FIA needs [beam, step, head, dim].
        # Each program owns one beam and writes only its current slot in the bank.
        beam = pid - prefix_tiles
        i = tl.arange(0, 256)
        for head in tl.static_range(2):
            bank = beam * beam_size + head * (2 * 256) + i
            dst = prefix_tiles * tile + beam * (step + 1) * token_size + head * 256 + i
            if step == 1:
                tl.store(out_k + dst, tl.load(bank_k + bank))
                tl.store(out_v + dst, tl.load(bank_v + bank))
            k = tl.load(key + beam * stride_k + head * 256 + i)
            v = tl.load(value + beam * stride_v + head * 256 + i)
            tl.store(bank_k + bank + step * 256, k)
            tl.store(bank_v + bank + step * 256, v)
            tl.store(out_k + dst + step * token_size, k)
            tl.store(out_v + dst + step * token_size, v)


def pack_gqa_kv(cache, table, suffix, key, value, length, step, *, profiling=False):
    """Use the aligned 128-beam layout only. Other layouts keep the Torch path."""
    token_size = 2 * 256
    if (
        key.device.type != "npu"
        or step not in (0, 1)
        or length <= 0
        or length % 128
        or cache.ndim != 5
        or cache.shape[0] != 2
        or cache.shape[2:] != (128, 2, 256)
        or (length + 128 * 2) * token_size > torch.iinfo(torch.int32).max
        or not can_pack_gqa_cache(cache, profiling=profiling)
        or not cache.is_contiguous()
        or table.ndim != 2
        or table.shape[0] != 1
        or length // 128 > table.shape[1]
        or table.stride(1) != 1
        or table.dtype != torch.int32
        or table.device != key.device
        or len(suffix) != 2
        or any(t.shape != (1, 128, 2, 2, 256) or not t.is_contiguous() for t in suffix)
        or any(
            t.shape != (128, 2, 256)
            or t.stride()[1:] != (256, 1)
            or not token_size <= t.stride(0) <= torch.iinfo(torch.int32).max // 128
            for t in (key, value)
        )
        or any(
            t.device != key.device or t.dtype != torch.bfloat16
            for t in (key, value, cache, *suffix)
        )
    ):
        return None
    tile = 16384
    prefix_tiles = length * token_size // tile
    shape = (1, length + 128 * (step + 1), 2, 256)
    out_k, out_v = key.new_empty(shape), value.new_empty(shape)
    pages_k, pages_v = cache.unbind(0)
    _pack_gqa_kv[(prefix_tiles + 128,)](
        pages_k,
        pages_v,
        table,
        suffix[0],
        suffix[1],
        key,
        value,
        out_k,
        out_v,
        cache.shape[1],
        prefix_tiles,
        step,
        key.stride(0),
        value.stride(0),
        tile,
    )
    return out_k, out_v
