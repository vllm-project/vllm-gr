# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# SPDX-FileCopyrightText: Copyright (c) 2025 Huawei Technologies Co., Ltd.
"""A2 SIMD QKV split, Q/K RMSNorm and full NeoX RoPE.

Adapted from vLLM-Ascend v0.30.0rc2, Apache-2.0:
vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_rope.py.
Only the Qwen3 no-norm-bias, full-head-128 path is used. The norm intermediate
and outputs retain the input scalar type (BF16 or FP16).
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import (
    extract_slice,
    get_element,
    insert_slice,
)


@triton.jit
def _split_qkv_norm_rope(
    input_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    q_weight_ptr,
    k_weight_ptr,
    positions_ptr,
    cache_ptr,
    num_tokens,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    TOTAL_SIZE: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    EPS: tl.constexpr,
    CORES: tl.constexpr,
    ROW_TILE: tl.constexpr,
    V_ROW_TILE: tl.constexpr,
    suffix_k=None,
    suffix_v=None,
    step_ptr=None,
    STEPS: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    scalar_dtype: tl.constexpr = input_ptr.dtype.element_ty
    if STEPS:
        # Only whole tiles are bound for decode. Each core visits every
        # CORES-th tile, so no per-head scatter mask is needed.
        slot = tl.load(step_ptr) - 1
        first_tile = pid
        stop_tile = num_tokens // ROW_TILE
        stride = CORES
        last_row = num_tokens
        row_offsets = tl.arange(0, ROW_TILE)
    else:
        rows_per_core = tl.cdiv(num_tokens, CORES)
        first_row = pid * rows_per_core
        last_row = min(first_row + rows_per_core, num_tokens)
        first_tile = 0
        stop_tile = tl.cdiv(rows_per_core, ROW_TILE)
        stride = 1
        row_offsets = first_row + tl.arange(0, ROW_TILE)
    qk_cols = tl.arange(0, Q_SIZE + KV_SIZE)
    q_cols = tl.arange(0, Q_SIZE)
    kv_cols = tl.arange(0, KV_SIZE)
    rotary_cols = tl.arange(0, HEAD_DIM)
    q_weight = tl.load(q_weight_ptr + rotary_cols)
    k_weight = tl.load(k_weight_ptr + rotary_cols)

    for iteration in tl.range(first_tile, stop_tile, stride):
        rows = row_offsets + iteration * ROW_TILE
        valid = rows < last_row
        qk = tl.load(
            input_ptr + rows[:, None] * TOTAL_SIZE + qk_cols[None, :],
            mask=valid[:, None] & (qk_cols[None, :] < Q_SIZE + KV_SIZE),
            other=0,
        ).reshape(ROW_TILE * (Q_HEADS + KV_HEADS), HEAD_DIM)
        positions = tl.load(positions_ptr + rows, mask=valid, other=0)
        cache = tl.zeros((ROW_TILE, HEAD_DIM), dtype=scalar_dtype)
        for i in tl.range(ROW_TILE):
            position = get_element(positions, (i,))
            row = tl.load(cache_ptr + position * HEAD_DIM + rotary_cols)
            cache = insert_slice(
                cache, row.reshape(1, HEAD_DIM), offsets=(i, 0), sizes=(1, HEAD_DIM), strides=(1, 1)
            )
        cache = cache.reshape(ROW_TILE, 1, HEAD_DIM)
        # Native FP16 mRoPE multiplies and adds in FP32 after the RMSNorm
        # result has been rounded to FP16. Promote the shared coefficients
        # so neither product rounds before the rotation is complete.
        if scalar_dtype == tl.float16:
            cache = cache.to(tl.float32)
        cos = extract_slice(cache, offsets=(0, 0, 0), sizes=(ROW_TILE, 1, HALF), strides=(1, 1, 1))
        sin = extract_slice(
            cache, offsets=(0, 0, HALF), sizes=(ROW_TILE, 1, HALF), strides=(1, 1, 1)
        )

        # Reduce each head in FP32 using the original two-dimensional layout,
        # then round the weighted norm to model dtype before applying RoPE.
        qk_fp32 = qk.to(tl.float32)
        inv_rms = 1.0 / tl.sqrt(tl.sum(qk_fp32 * qk_fp32, axis=1) / HEAD_DIM + EPS)
        normalized = (qk_fp32 * inv_rms[:, None]).reshape(ROW_TILE, Q_HEADS + KV_HEADS, HEAD_DIM)
        q = extract_slice(
            normalized, offsets=(0, 0, 0), sizes=(ROW_TILE, Q_HEADS, HEAD_DIM), strides=(1, 1, 1)
        )
        q = (q * q_weight).to(scalar_dtype)
        q_left = extract_slice(
            q, offsets=(0, 0, 0), sizes=(ROW_TILE, Q_HEADS, HALF), strides=(1, 1, 1)
        )
        q_right = extract_slice(
            q, offsets=(0, 0, HALF), sizes=(ROW_TILE, Q_HEADS, HALF), strides=(1, 1, 1)
        )
        q_rotated = tl.zeros((ROW_TILE, Q_HEADS, HEAD_DIM), dtype=scalar_dtype)
        q_rotated = insert_slice(
            q_rotated,
            (q_left * cos - q_right * sin).to(scalar_dtype),
            offsets=(0, 0, 0),
            sizes=(ROW_TILE, Q_HEADS, HALF),
            strides=(1, 1, 1),
        )
        q_rotated = insert_slice(
            q_rotated,
            (q_right * cos + q_left * sin).to(scalar_dtype),
            offsets=(0, 0, HALF),
            sizes=(ROW_TILE, Q_HEADS, HALF),
            strides=(1, 1, 1),
        )
        tl.store(
            q_ptr + rows[:, None] * Q_SIZE + q_cols[None, :],
            q_rotated.reshape(ROW_TILE, Q_SIZE),
            mask=valid[:, None] & (q_cols[None, :] < Q_SIZE),
        )

        k = extract_slice(
            normalized,
            offsets=(0, Q_HEADS, 0),
            sizes=(ROW_TILE, KV_HEADS, HEAD_DIM),
            strides=(1, 1, 1),
        )
        k = (k * k_weight).to(scalar_dtype)
        k_left = extract_slice(
            k, offsets=(0, 0, 0), sizes=(ROW_TILE, KV_HEADS, HALF), strides=(1, 1, 1)
        )
        k_right = extract_slice(
            k, offsets=(0, 0, HALF), sizes=(ROW_TILE, KV_HEADS, HALF), strides=(1, 1, 1)
        )
        k_rotated = tl.zeros((ROW_TILE, KV_HEADS, HEAD_DIM), dtype=scalar_dtype)
        k_rotated = insert_slice(
            k_rotated,
            (k_left * cos - k_right * sin).to(scalar_dtype),
            offsets=(0, 0, 0),
            sizes=(ROW_TILE, KV_HEADS, HALF),
            strides=(1, 1, 1),
        )
        k_rotated = insert_slice(
            k_rotated,
            (k_right * cos + k_left * sin).to(scalar_dtype),
            offsets=(0, 0, HALF),
            sizes=(ROW_TILE, KV_HEADS, HALF),
            strides=(1, 1, 1),
        )
        tl.store(
            k_ptr + rows[:, None] * KV_SIZE + kv_cols[None, :],
            k_rotated.reshape(ROW_TILE, KV_SIZE),
            mask=valid[:, None] & (kv_cols[None, :] < KV_SIZE),
        )

        if STEPS:
            # Preserve normal K/V outputs for any other consumers. Represent
            # the cache write as a rectangle of heads with contiguous lanes.
            start = iteration * ROW_TILE
            values = tl.load(
                input_ptr + rows[:, None] * TOTAL_SIZE + Q_SIZE + KV_SIZE + kv_cols[None, :]
            )
            tl.store(v_ptr + rows[:, None] * KV_SIZE + kv_cols[None, :], values)
            if (slot >= 0) & (slot < STEPS):
                head_rows = tl.arange(0, ROW_TILE * KV_HEADS)
                base = start * KV_SIZE * STEPS + slot * HEAD_DIM
                offsets = head_rows[:, None] * (STEPS * HEAD_DIM) + rotary_cols[None, :]
                tl.store(
                    suffix_k + base + offsets, k_rotated.reshape(ROW_TILE * KV_HEADS, HEAD_DIM)
                )
                tl.store(suffix_v + base + offsets, values.reshape(ROW_TILE * KV_HEADS, HEAD_DIM))

    if not STEPS:
        # V is unchanged by normalization and rotary embedding.
        v_rows = first_row + tl.arange(0, V_ROW_TILE)
        for _ in tl.range(tl.cdiv(rows_per_core, V_ROW_TILE)):
            valid = v_rows < last_row
            mask = valid[:, None] & (kv_cols[None, :] < KV_SIZE)
            values = tl.load(
                input_ptr + v_rows[:, None] * TOTAL_SIZE + Q_SIZE + KV_SIZE + kv_cols[None, :],
                mask=mask,
                other=0,
            )
            tl.store(v_ptr + v_rows[:, None] * KV_SIZE + kv_cols[None, :], values, mask=mask)
            v_rows += V_ROW_TILE


@lru_cache(maxsize=None)
def _vector_cores(device_index: int) -> int:
    return int(
        triton.runtime.driver.active.utils.get_device_properties(device_index)["num_vectorcore"]
    )


def fused_qkv_rmsnorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    head_dim = 128
    tokens = qkv.shape[0]
    total_size = q_size + 2 * kv_size
    # Layout preconditions are also required by the FX replacement.
    assert qkv.ndim == 2 and qkv.shape[1] == total_size and qkv.is_contiguous()
    assert q_size % head_dim == 0 and kv_size % head_dim == 0 and q_size > 0 and kv_size > 0
    assert qkv.dtype in (torch.bfloat16, torch.float16)
    assert q_weight.shape == k_weight.shape == (head_dim,)
    assert q_weight.dtype == k_weight.dtype == cos_sin_cache.dtype == qkv.dtype
    assert cos_sin_cache.ndim == 2 and cos_sin_cache.shape[1] == head_dim
    assert positions.shape == (tokens,) and positions.dtype == torch.int64
    assert q_weight.is_contiguous() and k_weight.is_contiguous()
    assert cos_sin_cache.is_contiguous() and positions.is_contiguous()

    q = qkv.new_empty((tokens, q_size))
    k = qkv.new_empty((tokens, kv_size))
    v = qkv.new_empty((tokens, kv_size))
    if tokens == 0:
        return q, k, v
    cores = _vector_cores(
        qkv.device.index if qkv.device.index is not None else torch.npu.current_device()
    )
    q_heads, kv_heads = q_size // head_dim, kv_size // head_dim
    # Preserve the original conservative A2 SIMD tile budget.
    ub_size = 87040
    factor = 5 * q_size + 3 * kv_size + head_dim * 2 + q_heads * head_dim // 2
    row_tile = max(1, ub_size // qkv.element_size() // factor)
    v_row_tile = max(1, ub_size // qkv.element_size() // (kv_size + 1))
    from ..sid_capture import active_decode

    binding = active_decode()
    dest = None
    if binding is not None and tokens % row_tile == 0:
        dest = binding.destination(q_weight, k_weight, qkv, kv_size)
    extra = {}
    if dest is not None:
        name, sk, sv, step = dest
        extra = dict(suffix_k=sk, suffix_v=sv, step_ptr=step, STEPS=sk.shape[3])
    _split_qkv_norm_rope[(cores, 1, 1)](
        qkv,
        q,
        k,
        v,
        q_weight,
        k_weight,
        positions,
        cos_sin_cache,
        tokens,
        q_size,
        kv_size,
        total_size,
        q_heads,
        kv_heads,
        head_dim,
        head_dim // 2,
        eps,
        cores,
        row_tile,
        v_row_tile,
        **extra,
    )
    if binding is not None and dest is not None:
        binding.record(name, q, k, v)
    return q, k, v
