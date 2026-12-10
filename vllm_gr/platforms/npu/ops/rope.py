# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# SPDX-FileCopyrightText: Copyright (c) 2025 Huawei Technologies Co., Ltd.
"""A2 full-head NeoX rotary embedding with FP32 rotary arithmetic.

The paired Q/K tile layout follows the vLLM-Ascend v0.34.0rc1 Triton RoPE
implementation. This backend only needs the full 128-element NeoX path.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_neox(
    q_ptr,
    k_ptr,
    positions_ptr,
    cache_ptr,
    rows,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_TILE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, 64)
    heads = tl.arange(0, HEAD_TILE)
    for row in tl.range(pid, rows, tl.num_programs(0)):
        pos = tl.load(positions_ptr + row).to(tl.int64)
        cos = tl.load(cache_ptr + pos * 128 + lanes).to(tl.float32)
        sin = tl.load(cache_ptr + pos * 128 + lanes + 64).to(tl.float32)
        for head in tl.range(0, Q_HEADS, HEAD_TILE):
            offset = (row * Q_HEADS + head + heads[:, None]) * 128 + lanes[None, :]
            mask = head + heads[:, None] < Q_HEADS
            left = tl.load(q_ptr + offset, mask=mask, other=0).to(tl.float32)
            right = tl.load(q_ptr + offset + 64, mask=mask, other=0).to(tl.float32)
            tl.store(q_ptr + offset, left * cos - right * sin, mask=mask)
            tl.store(q_ptr + offset + 64, right * cos + left * sin, mask=mask)
        for head in tl.range(0, K_HEADS, HEAD_TILE):
            offset = (row * K_HEADS + head + heads[:, None]) * 128 + lanes[None, :]
            mask = head + heads[:, None] < K_HEADS
            left = tl.load(k_ptr + offset, mask=mask, other=0).to(tl.float32)
            right = tl.load(k_ptr + offset + 64, mask=mask, other=0).to(tl.float32)
            tl.store(k_ptr + offset, left * cos - right * sin, mask=mask)
            tl.store(k_ptr + offset + 64, right * cos + left * sin, mask=mask)


@lru_cache(maxsize=None)
def _vector_cores(device_index: int) -> int:
    return int(
        triton.runtime.driver.active.utils.get_device_properties(device_index)["num_vectorcore"]
    )


def neox_rope_a2(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = positions.numel()
    q = query.contiguous().view(rows, -1, 128)
    k = key.contiguous().view(rows, -1, 128)
    # A2 UB capacity bounds the FP32 head tile to 32 heads.
    _rotate_neox[(min(rows, _vector_cores(query.device.index or 0)),)](
        q, k, positions.contiguous(), cache.contiguous(), rows, q.shape[1], k.shape[1], 32
    )
    return q.view(query.shape), k.view(key.shape)
