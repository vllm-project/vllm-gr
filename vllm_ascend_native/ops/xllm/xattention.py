# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Eager xLLM Beam decode using the fused XAttention operator."""

from __future__ import annotations

from types import ModuleType

import torch

from .loader import require_ops


def _custom_ops() -> ModuleType:
    return require_ops("cache_unshared_kv", "x_attention")


def is_available() -> bool:
    """Whether the Python binding exposes both required Beam operators."""
    try:
        _custom_ops()
    except RuntimeError:
        return False
    return True


def xattention_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    paged_kv: torch.Tensor,
    block_table: torch.Tensor,
    prefix_lens: torch.Tensor,
    suffix_k: torch.Tensor,
    suffix_v: torch.Tensor,
    decode_step: int,
    scale: float,
    *,
    step_tensor: torch.Tensor | None = None,
    beam_slots: torch.Tensor | None = None,
    appended: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Append the current Beam KV and run fused shared/unshared attention.

    Query/key/value rows use request-major order: [B*W, heads, D]. The
    native paged cache has separate contiguous K/V planes [2, pages, N,
    Hkv, D]. The active suffix banks have shape [B, W, Hkv, max_steps, D].
    The block table and prefix lengths are int32 NPU tensors with one row
    per request. ``decode_step`` is zero-based; xLLM consumes a one-based
    int32 device tensor for both the write and the attention valid length.

    Only suffix storage is updated. Shared prefix pages remain unchanged.
    A bound QKV producer can supply the current slot via ``appended``.
    The optional output must be disjoint from the attention inputs.
    """
    ops = _custom_ops()
    batch, width, kv_heads, max_steps, head_dim = suffix_k.shape
    if not 0 <= decode_step < max_steps:
        raise ValueError("Beam decode step exceeds the suffix KV capacity")
    kv_shape = (batch * width, kv_heads, head_dim)
    if (
        suffix_v.shape != suffix_k.shape
        or key.shape != kv_shape
        or value.shape != kv_shape
        or query.shape[0] != batch * width
        or query.shape[-1] != head_dim
        or block_table.shape[0] != batch
        or prefix_lens.shape != (batch,)
    ):
        raise ValueError("XAttention inputs do not match the active Beam geometry")

    step = (
        step_tensor
        if step_tensor is not None
        else torch.tensor([decode_step + 1], dtype=torch.int32, device=query.device)
    )
    if not appended:
        slots = (
            beam_slots
            if beam_slots is not None
            else torch.arange(batch, dtype=torch.int32, device=query.device)
        )
        ops.cache_unshared_kv(suffix_k, suffix_v, key.contiguous(), value.contiguous(), slots, step)

    args = (
        query.contiguous(),
        paged_kv[0],
        paged_kv[1],
        suffix_k.view(batch * width, kv_heads, max_steps, head_dim),
        suffix_v.view(batch * width, kv_heads, max_steps, head_dim),
        block_table.contiguous(),
        None,  # The unshared suffix banks use implicit contiguous row mapping.
        prefix_lens.contiguous(),
        step,
        float(scale),
    )
    if out is not None:
        from ._xattention_out import get_x_attention_out

        op = get_x_attention_out(out)
        if (
            op is not None
            and out.shape == query.shape
            and out.dtype == query.dtype
            and out.device == query.device
            and out.is_contiguous()
            and all(
                t.untyped_storage().data_ptr() != out.untyped_storage().data_ptr()
                for t in (*args, key, value)
                if isinstance(t, torch.Tensor)
            )
        ):
            op(*args, out)
            return out
    return ops.x_attention(*args)


__all__ = ["is_available", "xattention_decode"]
