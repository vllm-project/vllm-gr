# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Duplicate-safe, bit-exact all-layer CUDA KV gather/scatter primitives."""

from typing import Any

import torch
import triton
import triton.language as tl

# mypy: disable-error-code="misc,no-untyped-def"


@triton.jit
def _select_kv_gather_kernel(
    pool_k_ptrs,  # int64 [L]: per-layer key pool base byte addresses
    pool_v_ptrs,  # int64 [L]: per-layer value pool base byte addresses
    aux_k_addr,  # int64: aux key scratch base byte address ([L, W, H, S, D])
    aux_v_addr,  # int64: aux value scratch base byte address
    pool_slot_offset,  # byte offset of the active batch slot
    n,  # live beam count (<= pool width)
    steps,  # reorder range = decode_step + 1
    beam_index_ptr,  # [n] source beam for each destination beam
    H: tl.constexpr,  # num_kv_heads
    BLOCK_D: tl.constexpr,  # next_power_of_2(head_dim)
    D,  # head_dim (masked against BLOCK_D)
    stride_pw,
    stride_ph,
    stride_ps,  # pool strides (beam/head/step)
    stride_al,
    stride_aw,
    stride_ah,
    stride_as,  # aux strides (layer-first)
    active_mask=None,
    execute=None,
    DEVICE_STEPS: tl.constexpr = False,
):
    pid = tl.program_id(0)  # layer * (n * H) + i * H + h
    per_layer = n * H
    layer = pid // per_layer
    rem = pid % per_layer
    i = rem // H
    h = rem % H
    if DEVICE_STEPS:
        enabled = tl.load(execute) & tl.load(active_mask + i)
        if not enabled:
            return
        steps = tl.load(steps) + 1
    j = tl.load(beam_index_ptr + i)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    # int64 byte addresses → uint16 pointers: element offsets map 1:1 for
    # any 2-byte dtype, so the copy is bit-exact without a dtype anchor
    # (a typed aux pointer would silently CONVERT uint16→bf16 values).
    k_src = (tl.load(pool_k_ptrs + layer) + pool_slot_offset).to(tl.pointer_type(tl.uint16))
    v_src = (tl.load(pool_v_ptrs + layer) + pool_slot_offset).to(tl.pointer_type(tl.uint16))
    k_dst = aux_k_addr.to(tl.pointer_type(tl.uint16))
    v_dst = aux_v_addr.to(tl.pointer_type(tl.uint16))
    src_off = j * stride_pw + h * stride_ph
    dst_off = layer * stride_al + i * stride_aw + h * stride_ah
    for s in range(steps):
        src = src_off + s * stride_ps + d
        dst = dst_off + s * stride_as + d
        tl.store(k_dst + dst, tl.load(k_src + src, mask=mask), mask=mask)
        tl.store(v_dst + dst, tl.load(v_src + src, mask=mask), mask=mask)


@triton.jit
def _select_kv_gather_vec4_kernel(
    pool_k_ptrs,
    pool_v_ptrs,
    aux_k_addr,
    aux_v_addr,
    pool_slot_offset,
    n,
    steps,
    beam_index_ptr,
    H: tl.constexpr,
    BLOCK_D_VEC: tl.constexpr,
    D_VEC,
    stride_pw_vec,
    stride_ph_vec,
    stride_ps_vec,
    stride_al_vec,
    stride_aw_vec,
    stride_ah_vec,
    stride_as_vec,
    active_mask=None,
    execute=None,
    DEVICE_STEPS: tl.constexpr = False,
):
    """64-bit coalesced all-layer KV gather (4x uint16 per lane, bit-exact)."""
    pid = tl.program_id(0)
    per_layer = n * H
    layer = pid // per_layer
    rem = pid % per_layer
    i = rem // H
    h = rem % H
    if DEVICE_STEPS:
        enabled = tl.load(execute) & tl.load(active_mask + i)
        if not enabled:
            return
        steps = tl.load(steps) + 1
    j = tl.load(beam_index_ptr + i)
    d = tl.arange(0, BLOCK_D_VEC)
    mask = d < D_VEC
    k_src = (tl.load(pool_k_ptrs + layer) + pool_slot_offset).to(tl.pointer_type(tl.uint64))
    v_src = (tl.load(pool_v_ptrs + layer) + pool_slot_offset).to(tl.pointer_type(tl.uint64))
    k_dst = aux_k_addr.to(tl.pointer_type(tl.uint64))
    v_dst = aux_v_addr.to(tl.pointer_type(tl.uint64))
    src_off = j * stride_pw_vec + h * stride_ph_vec
    dst_off = layer * stride_al_vec + i * stride_aw_vec + h * stride_ah_vec
    for s in range(steps):
        src = src_off + s * stride_ps_vec + d
        dst = dst_off + s * stride_as_vec + d
        k_val = tl.load(k_src + src, mask=mask)
        v_val = tl.load(v_src + src, mask=mask)
        tl.store(k_dst + dst, k_val, mask=mask)
        tl.store(v_dst + dst, v_val, mask=mask)


@triton.jit
def _select_kv_scatter_kernel(
    pool_k_ptrs,  # int64 [L]: per-layer key pool base byte addresses
    pool_v_ptrs,  # int64 [L]: per-layer value pool base byte addresses
    aux_k_addr,  # int64: aux key scratch base byte address ([L, W, H, S, D])
    aux_v_addr,  # int64: aux value scratch base byte address
    pool_slot_offset,  # byte offset of the active batch slot
    n,  # live beam count (<= pool width)
    steps,  # reorder range = decode_step + 1
    H: tl.constexpr,  # num_kv_heads
    BLOCK_D: tl.constexpr,  # next_power_of_2(head_dim)
    D,  # head_dim (masked against BLOCK_D)
    stride_pw,
    stride_ph,
    stride_ps,  # pool strides (beam/head/step)
    stride_al,
    stride_aw,
    stride_ah,
    stride_as,  # aux strides (layer-first)
    active_mask=None,
    execute=None,
    DEVICE_STEPS: tl.constexpr = False,
):
    pid = tl.program_id(0)  # layer * (n * H) + i * H + h
    per_layer = n * H
    layer = pid // per_layer
    rem = pid % per_layer
    i = rem // H
    h = rem % H
    if DEVICE_STEPS:
        enabled = tl.load(execute) & tl.load(active_mask + i)
        if not enabled:
            return
        steps = tl.load(steps) + 1
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    k_dst = (tl.load(pool_k_ptrs + layer) + pool_slot_offset).to(tl.pointer_type(tl.uint16))
    v_dst = (tl.load(pool_v_ptrs + layer) + pool_slot_offset).to(tl.pointer_type(tl.uint16))
    k_src = aux_k_addr.to(tl.pointer_type(tl.uint16))
    v_src = aux_v_addr.to(tl.pointer_type(tl.uint16))
    src_off = layer * stride_al + i * stride_aw + h * stride_ah
    dst_off = i * stride_pw + h * stride_ph
    for s in range(steps):
        src = src_off + s * stride_as + d
        dst = dst_off + s * stride_ps + d
        tl.store(k_dst + dst, tl.load(k_src + src, mask=mask), mask=mask)
        tl.store(v_dst + dst, tl.load(v_src + src, mask=mask), mask=mask)


@triton.jit
def _select_kv_scatter_vec4_kernel(
    pool_k_ptrs,
    pool_v_ptrs,
    aux_k_addr,
    aux_v_addr,
    pool_slot_offset,
    n,
    steps,
    H: tl.constexpr,
    BLOCK_D_VEC: tl.constexpr,
    D_VEC,
    stride_pw_vec,
    stride_ph_vec,
    stride_ps_vec,
    stride_al_vec,
    stride_aw_vec,
    stride_ah_vec,
    stride_as_vec,
    active_mask=None,
    execute=None,
    DEVICE_STEPS: tl.constexpr = False,
):
    """64-bit coalesced all-layer KV scatter (4x uint16 per lane, bit-exact)."""
    pid = tl.program_id(0)
    per_layer = n * H
    layer = pid // per_layer
    rem = pid % per_layer
    i = rem // H
    h = rem % H
    if DEVICE_STEPS:
        enabled = tl.load(execute) & tl.load(active_mask + i)
        if not enabled:
            return
        steps = tl.load(steps) + 1
    d = tl.arange(0, BLOCK_D_VEC)
    mask = d < D_VEC
    k_dst = (tl.load(pool_k_ptrs + layer) + pool_slot_offset).to(tl.pointer_type(tl.uint64))
    v_dst = (tl.load(pool_v_ptrs + layer) + pool_slot_offset).to(tl.pointer_type(tl.uint64))
    k_src = aux_k_addr.to(tl.pointer_type(tl.uint64))
    v_src = aux_v_addr.to(tl.pointer_type(tl.uint64))
    src_off = layer * stride_al_vec + i * stride_aw_vec + h * stride_ah_vec
    dst_off = i * stride_pw_vec + h * stride_ph_vec
    for s in range(steps):
        src = src_off + s * stride_as_vec + d
        dst = dst_off + s * stride_ps_vec + d
        k_val = tl.load(k_src + src, mask=mask)
        v_val = tl.load(v_src + src, mask=mask)
        tl.store(k_dst + dst, k_val, mask=mask)
        tl.store(v_dst + dst, v_val, mask=mask)


def can_use_vec4_kv_reorder(
    head_dim: int,
    slot_off: int,
    pool_strides: tuple[int, ...],
    aux_strides: tuple[int, ...],
    aux_k_addr: int,
    aux_v_addr: int,
    pool_addrs: tuple[int, ...],
    *,
    element_size: int = 2,
) -> bool:
    """Return True when 64-bit (4x uint16) vectorized KV reorder is alignment-safe."""
    if element_size != 2 or head_dim <= 0 or head_dim % 4 != 0:
        return False
    if len(pool_strides) != 5 or len(aux_strides) != 5:
        return False
    if not pool_addrs:
        return False
    if pool_strides[4] != 1 or aux_strides[4] != 1:
        return False
    if slot_off % 8 != 0 or aux_k_addr % 8 != 0 or aux_v_addr % 8 != 0:
        return False
    if any(addr % 8 != 0 for addr in pool_addrs):
        return False
    return all(
        s % 4 == 0
        for s in (
            pool_strides[0],
            pool_strides[1],
            pool_strides[2],
            pool_strides[3],
            aux_strides[0],
            aux_strides[1],
            aux_strides[2],
            aux_strides[3],
        )
    )


def build_vec4_kv_reorder_kwargs(
    head_dim: int,
    num_heads: int,
    pool_strides: tuple[int, ...],
    aux_strides: tuple[int, ...],
    *,
    active_mask: torch.Tensor | None = None,
    execute: torch.Tensor | None = None,
    device_steps: bool = False,
) -> dict[str, Any]:
    """Build shared Triton launch kwargs for 64-bit vec4 KV gather/scatter kernels."""
    d_vec = head_dim // 4
    block_d_vec = triton.next_power_of_2(d_vec)
    kwargs: dict[str, Any] = {
        "H": num_heads,
        "BLOCK_D_VEC": block_d_vec,
        "D_VEC": d_vec,
        "stride_pw_vec": pool_strides[1] // 4,
        "stride_ph_vec": pool_strides[2] // 4,
        "stride_ps_vec": pool_strides[3] // 4,
        "stride_al_vec": aux_strides[0] // 4,
        "stride_aw_vec": aux_strides[1] // 4,
        "stride_ah_vec": aux_strides[2] // 4,
        "stride_as_vec": aux_strides[3] // 4,
        "num_warps": 1 if block_d_vec <= 32 else (2 if block_d_vec <= 64 else 4),
    }
    if device_steps:
        kwargs["active_mask"] = active_mask
        kwargs["execute"] = execute
        kwargs["DEVICE_STEPS"] = True
    return kwargs


def select_unshared_kv_fused(
    beam_index: torch.Tensor,  # [n] source beam index for each beam
    slot: int,
    unshared_key_caches: list[torch.Tensor],
    unshared_value_caches: list[torch.Tensor],
    decode_step: int,
    aux_key: torch.Tensor,  # [L, W, H, max_steps, D] per-layer scratch
    aux_value: torch.Tensor,
    pool_key_ptrs: torch.Tensor | None = None,
    pool_value_ptrs: torch.Tensor | None = None,
    *,
    validate_layout: bool = True,
) -> bool:
    """Triton fast path for select_unshared_kv; returns False when unavailable.

    Same semantics as select_unshared_kv's aux-buf path — reorder the first
    ``n`` beams' ``[0:decode_step+1]`` KV through the scratch buffer — as one
    gather + one scatter launch across all layers (per-layer pool base
    addresses passed as an int64 pointer table; uint16 pointer casts make
    the copy bit-exact for any 2-byte dtype). Requires the per-layer aux
    buffers: every layer stages through its own slice, so the single
    all-layer launch cannot cross-clobber staging data.
    """
    if not unshared_key_caches or len(unshared_value_caches) != len(unshared_key_caches):
        return False
    n = beam_index.shape[0]
    first = unshared_key_caches[0]
    if not first.is_cuda or first.dim() != 5 or first.element_size() != 2:
        return False
    device = first.device
    aux_strides = aux_key.stride()
    if (
        aux_key.dim() != 5
        or aux_key.shape[0] != len(unshared_key_caches)
        or aux_key.device != device
        or aux_key.element_size() != 2
        or aux_value.shape != aux_key.shape
        or aux_value.stride() != aux_strides
        or aux_value.device != device
        or aux_value.element_size() != 2
    ):
        return False  # unexpected aux layout or dtype → Python fallback
    _, _, H, _, D = aux_key.shape
    steps = decode_step + 1
    # All layers must share 2-byte storage and layout, and the head_dim axis
    # must be unit-stride in both pool and aux.
    ref_strides = first.stride()
    if ref_strides[4] != 1 or aux_strides[4] != 1:
        return False
    if not beam_index.is_contiguous():
        return False

    k_addrs: list[int] = []
    v_addrs: list[int] = []
    for k_pool, v_pool in zip(unshared_key_caches, unshared_value_caches):
        if k_pool.element_size() != 2 or v_pool.element_size() != 2:
            return False
        if validate_layout and (
            k_pool.stride() != ref_strides
            or v_pool.stride() != ref_strides
            or k_pool.device != device
            or v_pool.device != device
        ):
            return False
        k_addrs.append(k_pool.data_ptr())
        v_addrs.append(v_pool.data_ptr())

    if pool_key_ptrs is None or pool_value_ptrs is None:
        k_ptrs = torch.tensor(k_addrs, dtype=torch.int64, device=device)
        v_ptrs = torch.tensor(v_addrs, dtype=torch.int64, device=device)
    else:
        k_ptrs = pool_key_ptrs
        v_ptrs = pool_value_ptrs
        if validate_layout:
            expected = (len(unshared_key_caches),)
            for ptrs in (k_ptrs, v_ptrs):
                if (
                    ptrs.device != device
                    or ptrs.dtype != torch.int64
                    or tuple(ptrs.shape) != expected
                    or not ptrs.is_contiguous()
                ):
                    return False
    # The batch-slot offset advances the byte addresses directly instead of
    # passing a stride_pb argument into the kernels.
    slot_off = slot * ref_strides[0] * 2
    grid = (len(unshared_key_caches) * n * H,)
    aux_k_addr = aux_key.data_ptr()
    aux_v_addr = aux_value.data_ptr()
    base_args = (
        k_ptrs,
        v_ptrs,
        aux_k_addr,
        aux_v_addr,
        slot_off,
        n,
        steps,
    )
    pool_addrs = (*k_addrs, *v_addrs)
    if can_use_vec4_kv_reorder(
        D,
        slot_off,
        ref_strides,
        aux_strides,
        aux_k_addr,
        aux_v_addr,
        pool_addrs,
        element_size=2,
    ):
        vec_kwargs = build_vec4_kv_reorder_kwargs(D, H, ref_strides, aux_strides)
        _select_kv_gather_vec4_kernel[grid](*base_args, beam_index, **vec_kwargs)
        _select_kv_scatter_vec4_kernel[grid](*base_args, **vec_kwargs)
        return True
    kernel_kwargs = {
        "H": H,
        "BLOCK_D": triton.next_power_of_2(D),
        "D": D,
        "stride_pw": ref_strides[1],
        "stride_ph": ref_strides[2],
        "stride_ps": ref_strides[3],
        "stride_al": aux_strides[0],
        "stride_aw": aux_strides[1],
        "stride_ah": aux_strides[2],
        "stride_as": aux_strides[3],
    }
    _select_kv_gather_kernel[grid](*base_args, beam_index, **kernel_kwargs)
    _select_kv_scatter_kernel[grid](*base_args, **kernel_kwargs)
    return True
