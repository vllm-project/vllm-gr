# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA operator bundle with CPU-safe probing and lazy vendor/kernel imports."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from math import gcd
from typing import TYPE_CHECKING, Any

from vllm_gr.ops.contracts import (
    BackendCapabilities,
    OpsProbeReport,
)

if TYPE_CHECKING:
    from vllm_gr.constraints.backend import ConstraintOutput

CUDA_CAPABILITIES = BackendCapabilities(
    supports_beam_attn=True,
    supports_beam_step=True,
    supports_constrained_topk=True,
    supports_unconstrained_topk=True,
    supports_graph_capture=True,
    supports_stream_core_limits=False,
    kv_layouts=("paged_shared+contiguous_unshared",),
)

_CUDA_OP_MODULES = (
    "vllm_gr.ops.cuda.beam_selection",
    "vllm_gr.ops.cuda.beam_kv_cache",
    "vllm_gr.ops.cuda.beam_kv_reorder",
    "vllm_gr.ops.cuda.rec_constrained_topk",
    "vllm_gr.ops.cuda.unconstrained_topk",
)


def probe() -> OpsProbeReport:
    """Probe CUDA, Triton, and ``vllm_gr.ops.cuda`` availability safely on any host."""
    details: dict[str, str] = {}
    errors: list[str] = []

    cuda_available = False
    try:
        torch_mod = import_module("torch")
        cuda_ns = getattr(torch_mod, "cuda", None)
        is_avail = getattr(cuda_ns, "is_available", None)
        if bool(callable(is_avail) and is_avail()):
            device_count_fn = getattr(cuda_ns, "device_count", None)
            count = int(device_count_fn()) if callable(device_count_fn) else 1
            if count > 0:
                cuda_available = True
                details["torch_cuda"] = f"available (devices={count})"
            else:
                details["torch_cuda"] = f"unavailable (devices={count})"
                errors.append(f"CUDA device_count() returned {count}")
        else:
            details["torch_cuda"] = "unavailable"
            errors.append("torch.cuda.is_available() is False")
    except Exception as exc:
        cuda_available = False
        details["torch_cuda"] = "unavailable"
        errors.append(f"torch.cuda check failed: {exc}")

    triton_available = False
    try:
        triton_mod = import_module("triton")
        triton_available = True
        version = getattr(triton_mod, "__version__", "unknown")
        details["triton"] = f"available ({version})"
    except Exception as exc:
        details["triton"] = "unavailable"
        errors.append(f"triton unavailable: {exc}")

    cuda_ops_available = True
    missing_ops: list[str] = []
    for mod_name in _CUDA_OP_MODULES:
        try:
            import_module(mod_name)
        except Exception as exc:
            cuda_ops_available = False
            missing_ops.append(f"{mod_name} ({exc})")
    if cuda_ops_available:
        details["cuda_ops"] = "available"
    else:
        details["cuda_ops"] = "unavailable"
        errors.append(f"vllm_gr.ops.cuda unavailable: {'; '.join(missing_ops)}")

    beam_attn_available = False
    try:
        attn_mod = import_module("vllm_gr.v1.attention.backends.beam_attn_gpu")
        is_attn_avail = getattr(attn_mod, "is_available", None)
        beam_attn_available = bool(callable(is_attn_avail) and is_attn_avail())
        details["beam_attn"] = "available" if beam_attn_available else "unavailable"
    except Exception as exc:
        details["beam_attn"] = f"unavailable ({type(exc).__name__})"

    available = cuda_available and triton_available and cuda_ops_available
    capabilities = BackendCapabilities(
        supports_beam_attn=cuda_available and beam_attn_available,
        supports_beam_step=cuda_available and triton_available and cuda_ops_available,
        supports_constrained_topk=cuda_available and triton_available and cuda_ops_available,
        supports_unconstrained_topk=cuda_available and triton_available and cuda_ops_available,
        supports_graph_capture=cuda_available and triton_available,
        supports_stream_core_limits=False,
        kv_layouts=CUDA_CAPABILITIES.kv_layouts,
    )
    return OpsProbeReport(
        backend_id="cuda",
        available=available,
        capabilities=capabilities,
        details=details,
        errors=tuple(errors),
    )


def _has_internal_overlap(tensor: Any) -> bool:
    """Return True when distinct logical indices in ``tensor`` may address the same storage."""
    dims = [(int(st), int(sz)) for sz, st in zip(tensor.shape, tensor.stride()) if int(sz) > 1]
    if any(st <= 0 for st, _ in dims):
        return True
    dims.sort(key=lambda pair: pair[0])
    max_offset = 0
    for st, sz in dims:
        if st <= max_offset:
            return True
        max_offset += (sz - 1) * st
    return False


def _storage_byte_span(tensor: Any) -> tuple[int, int] | None:
    """Return conservative ``[lo, hi)`` byte span of ``tensor`` storage, or ``None`` if unknown."""
    try:
        base = int(tensor.untyped_storage().data_ptr())
    except Exception:
        return None
    if base == 0:
        return None
    elem = int(tensor.element_size())
    offset = int(tensor.storage_offset())
    lo = offset
    hi = offset
    for sz, st in zip(tensor.shape, tensor.stride()):
        size_i = int(sz)
        if size_i <= 1:
            continue
        delta = (size_i - 1) * int(st)
        if delta < 0:
            lo += delta
        else:
            hi += delta
    return base + lo * elem, base + (hi + 1) * elem


_MAX_COALESCED_INTERVALS = 2048


def _normalized_byte_layout(
    tensor: Any,
) -> tuple[int, int, int, list[tuple[int, int]]] | None:
    """Return ``(base, offset_bytes, block_bytes, outer_byte_dims)`` or ``None`` if unavailable.

    Coalesces contiguous inner dimensions into ``block_bytes`` and converts any
    negative strides into equivalent positive strides with adjusted ``offset_bytes``.
    """
    try:
        base = int(tensor.untyped_storage().data_ptr())
    except Exception:
        return None
    if base == 0:
        return None
    elem = int(tensor.element_size())
    offset = int(tensor.storage_offset())
    dims: list[tuple[int, int]] = []
    for sz, st in zip(tensor.shape, tensor.stride()):
        size_i = int(sz)
        if size_i <= 1:
            continue
        stride_i = int(st)
        if stride_i < 0:
            offset += (size_i - 1) * stride_i
            stride_i = -stride_i
        dims.append((stride_i, size_i))
    dims.sort(key=lambda pair: pair[0])

    block_elems = 1
    outer_idx = 0
    while outer_idx < len(dims):
        stride_i, size_i = dims[outer_idx]
        if stride_i <= block_elems:
            block_elems = (size_i - 1) * stride_i + block_elems
            outer_idx += 1
        else:
            break
    outer_byte_dims = [(stride_i * elem, size_i) for stride_i, size_i in dims[outer_idx:]]
    return base, offset * elem, block_elems * elem, outer_byte_dims


def _coalesced_byte_intervals(tensor: Any) -> list[tuple[int, int]] | None:
    """Return exact sorted ``[lo, hi)`` byte intervals for ``tensor``, or ``None`` if unavailable."""
    if int(tensor.numel()) == 0:
        return []
    layout = _normalized_byte_layout(tensor)
    if layout is None:
        return None
    base, offset_bytes, block_bytes, outer_byte_dims = layout
    total_intervals = 1
    for _, size_i in outer_byte_dims:
        total_intervals *= size_i
        if total_intervals > _MAX_COALESCED_INTERVALS:
            span = _storage_byte_span(tensor)
            return None if span is None else [span]

    starts = [offset_bytes]
    for stride_bytes, size_i in outer_byte_dims:
        starts = [s + idx * stride_bytes for s in starts for idx in range(size_i)]
    intervals = [(base + s, base + s + block_bytes) for s in starts]
    intervals.sort()
    return intervals


def _proves_modular_disjoint(
    layout_a: tuple[int, int, int, list[tuple[int, int]]],
    layout_b: tuple[int, int, int, list[tuple[int, int]]],
) -> bool:
    """Return True when multi-level stride-GCD congruence proves zero shared bytes.

    Tests absorbing progressively smaller outer dimensions into each tensor's
    inner cluster span while taking the GCD of the remaining periodic outer
    strides. This proves disjointness in O(dims^2) for arbitrary packed and
    capacity-sliced views (e.g. ``packed[:, :, :, :, :2, :].unbind(2)``) at
    any beam width without enumerating individual intervals.
    """
    base_a, offset_a, block_a, outer_a = layout_a
    base_b, offset_b, block_b, outer_b = layout_b
    thresholds = sorted(
        {stride_bytes for stride_bytes, _ in outer_a}
        | {stride_bytes for stride_bytes, _ in outer_b}
    )
    if not thresholds:
        return False
    byte_diff = (base_b + offset_b) - (base_a + offset_a)
    for threshold in thresholds:
        cluster_a = block_a
        stride_gcd = 0
        for stride_bytes, size_i in outer_a:
            if stride_bytes < threshold:
                cluster_a += (size_i - 1) * stride_bytes
            else:
                stride_gcd = gcd(stride_gcd, stride_bytes)
        cluster_b = block_b
        for stride_bytes, size_i in outer_b:
            if stride_bytes < threshold:
                cluster_b += (size_i - 1) * stride_bytes
            else:
                stride_gcd = gcd(stride_gcd, stride_bytes)
        if stride_gcd <= 0 or cluster_a + cluster_b > stride_gcd:
            continue
        delta = byte_diff % stride_gcd
        if delta >= cluster_a and delta + cluster_b <= stride_gcd:
            return True
    return False


def _tensors_may_overlap(first: Any, second: Any) -> bool:
    """Return True if two tensors may share overlapping storage bytes on the same device."""
    if first.device != second.device:
        return False
    if int(first.numel()) == 0 or int(second.numel()) == 0:
        return False
    span_a = _storage_byte_span(first)
    span_b = _storage_byte_span(second)
    if span_a is None or span_b is None:
        return True
    if not (span_a[0] < span_b[1] and span_b[0] < span_a[1]):
        return False
    layout_a = _normalized_byte_layout(first)
    layout_b = _normalized_byte_layout(second)
    if layout_a is None or layout_b is None:
        return True
    if _proves_modular_disjoint(layout_a, layout_b):
        return False
    intervals_a = _coalesced_byte_intervals(first)
    intervals_b = _coalesced_byte_intervals(second)
    if intervals_a is None or intervals_b is None:
        return True
    i = 0
    j = 0
    while i < len(intervals_a) and j < len(intervals_b):
        a_lo, a_hi = intervals_a[i]
        b_lo, b_hi = intervals_b[j]
        if a_lo < b_hi and b_lo < a_hi:
            return True
        if a_hi <= b_lo:
            i += 1
        else:
            j += 1
    return False


def _has_pairwise_storage_overlap(tensors: Any) -> bool:
    """Return True if any two nonempty tensors in ``tensors`` may share storage bytes."""
    by_device: dict[Any, list[tuple[int, int, int]]] = {}
    for idx, tensor in enumerate(tensors):
        if int(tensor.numel()) == 0:
            continue
        span = _storage_byte_span(tensor)
        if span is None:
            return True
        by_device.setdefault(tensor.device, []).append((span[0], span[1], idx))
    for device_spans in by_device.values():
        if len(device_spans) < 2:
            continue
        device_spans.sort()
        active: list[tuple[int, int]] = []
        for lo, hi, idx in device_spans:
            active = [(active_hi, active_idx) for active_hi, active_idx in active if active_hi > lo]
            for _, other_idx in active:
                if _tensors_may_overlap(tensors[idx], tensors[other_idx]):
                    return True
            active.append((hi, idx))
    return False


def _validate_select_unshared_kv_inputs(
    beam_index: Any,
    slot: int,
    unshared_key_caches: Any,
    unshared_value_caches: Any,
    decode_step: int,
    aux_key: Any,
    aux_value: Any,
) -> None:
    """Validate KV reorder inputs, dtypes, bounds, and writable-cache isolation before dispatch."""
    import torch

    if len(unshared_key_caches) != len(unshared_value_caches):
        raise ValueError("unshared_key_caches and unshared_value_caches must match in length")
    if (aux_key is None) != (aux_value is None):
        raise ValueError("aux_key and aux_value must both be provided or both be None")
    if isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
        raise ValueError("slot must be a non-negative integer")
    if isinstance(decode_step, bool) or not isinstance(decode_step, int) or decode_step < 0:
        raise ValueError("decode_step must be a non-negative integer")
    if not isinstance(beam_index, torch.Tensor) or beam_index.ndim != 1:
        raise ValueError("beam_index must be a 1-D integer tensor")
    if beam_index.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"beam_index must use torch.int32 or torch.int64, got {beam_index.dtype}")

    live_width = int(beam_index.shape[0])
    min_beam_width: int | None = None
    for layer_idx, (k_cache, v_cache) in enumerate(zip(unshared_key_caches, unshared_value_caches)):
        if (
            not isinstance(k_cache, torch.Tensor)
            or not isinstance(v_cache, torch.Tensor)
            or k_cache.ndim != 5
            or v_cache.ndim != 5
        ):
            raise ValueError(
                f"layer {layer_idx} unshared KV caches must be 5-D tensors "
                "[max_batch, beam_width, num_kv_heads, max_steps, head_dim]"
            )
        if k_cache.shape != v_cache.shape:
            raise ValueError(
                f"layer {layer_idx} key/value cache shapes must match: "
                f"{tuple(k_cache.shape)} vs {tuple(v_cache.shape)}"
            )
        if k_cache.dtype != v_cache.dtype or k_cache.device != v_cache.device:
            raise ValueError(f"layer {layer_idx} key/value caches must share dtype and device")
        if _has_internal_overlap(k_cache) or _has_internal_overlap(v_cache):
            raise ValueError(
                f"layer {layer_idx} unshared KV cache must not have internal storage overlap"
            )
        max_batch, beam_width, _heads, max_steps, _head_dim = k_cache.shape
        if slot >= max_batch:
            raise ValueError(f"slot {slot} is out of range for max_batch={max_batch}")
        if decode_step >= max_steps:
            raise ValueError(f"decode_step {decode_step} is out of range for max_steps={max_steps}")
        if live_width > beam_width:
            raise ValueError(
                f"beam_index length {live_width} exceeds cache beam_width={beam_width}"
            )
        beam_width_i = int(beam_width)
        min_beam_width = (
            beam_width_i if min_beam_width is None else min(min_beam_width, beam_width_i)
        )

    all_caches = [*unshared_key_caches, *unshared_value_caches]
    if len(all_caches) > 1 and _has_pairwise_storage_overlap(all_caches):
        raise ValueError("unshared KV caches must not alias each other")
    if any(_tensors_may_overlap(beam_index, cache) for cache in all_caches):
        raise ValueError("beam_index must not alias destination KV caches")

    cuda_ns = getattr(torch, "cuda", None)
    is_capturing_fn = getattr(cuda_ns, "is_current_stream_capturing", None)
    is_capturing = False
    if callable(is_capturing_fn):
        try:
            is_capturing = bool(is_capturing_fn())
        except Exception:
            is_capturing = False
    if is_capturing:
        raise RuntimeError(
            "CudaBeamStepOps.select_unshared_kv is an eager host-step operator and "
            "cannot run during CUDA graph capture"
        )

    if min_beam_width is not None and live_width > 0:
        min_parent = int(beam_index.min().item())
        max_parent = int(beam_index.max().item())
        if min_parent < 0 or max_parent >= min_beam_width:
            raise ValueError(
                f"beam_index values must lie in [0, {min_beam_width}), "
                f"got range [{min_parent}, {max_parent}]"
            )


def _can_use_aux_staging(
    beam_index: Any,
    aux_key: Any,
    aux_value: Any,
    unshared_key_caches: Any,
    unshared_value_caches: Any,
    decode_step: int,
    pool_key_ptrs: Any = None,
    pool_value_ptrs: Any = None,
) -> bool:
    """Return True when ``aux_key`` / ``aux_value`` safely match geometry and do not alias."""
    import torch

    if not isinstance(aux_key, torch.Tensor) or not isinstance(aux_value, torch.Tensor):
        return False
    num_layers = len(unshared_key_caches)
    if (
        aux_key.ndim != 5
        or aux_value.ndim != 5
        or aux_key.shape[0] != num_layers
        or aux_value.shape[0] != num_layers
        or aux_key.shape[3] < decode_step + 1
        or aux_value.shape[3] < decode_step + 1
    ):
        return False
    if _has_internal_overlap(aux_key) or _has_internal_overlap(aux_value):
        return False
    if (
        aux_key.is_neg()
        or aux_value.is_neg()
        or beam_index.is_neg()
        or aux_key.is_conj()
        or aux_value.is_conj()
    ):
        return False
    if _tensors_may_overlap(aux_key, aux_value):
        return False
    if _tensors_may_overlap(aux_key, beam_index) or _tensors_may_overlap(aux_value, beam_index):
        return False
    if (
        isinstance(pool_key_ptrs, torch.Tensor)
        and isinstance(pool_value_ptrs, torch.Tensor)
        and _tensors_may_overlap(pool_key_ptrs, pool_value_ptrs)
    ):
        return False
    if pool_key_ptrs is not None and pool_value_ptrs is not None:
        if (
            not isinstance(pool_key_ptrs, torch.Tensor)
            or not isinstance(pool_value_ptrs, torch.Tensor)
            or pool_key_ptrs.dtype != torch.int64
            or pool_value_ptrs.dtype != torch.int64
            or tuple(pool_key_ptrs.shape) != (num_layers,)
            or tuple(pool_value_ptrs.shape) != (num_layers,)
            or not pool_key_ptrs.is_contiguous()
            or not pool_value_ptrs.is_contiguous()
            or pool_key_ptrs.is_neg()
            or pool_value_ptrs.is_neg()
            or pool_key_ptrs.device.type == "meta"
            or pool_value_ptrs.device.type == "meta"
        ):
            return False
        expected_k = [int(k_cache.data_ptr()) for k_cache in unshared_key_caches]
        expected_v = [int(v_cache.data_ptr()) for v_cache in unshared_value_caches]
        actual_k = [int(addr) for addr in pool_key_ptrs.detach().to("cpu").tolist()]
        actual_v = [int(addr) for addr in pool_value_ptrs.detach().to("cpu").tolist()]
        if actual_k != expected_k or actual_v != expected_v:
            return False
    ptr_tensors = [
        ptrs for ptrs in (pool_key_ptrs, pool_value_ptrs) if isinstance(ptrs, torch.Tensor)
    ]
    for ptrs in ptr_tensors:
        if _tensors_may_overlap(aux_key, ptrs) or _tensors_may_overlap(aux_value, ptrs):
            return False
    for k_cache, v_cache in zip(unshared_key_caches, unshared_value_caches):
        if (
            k_cache.is_neg()
            or v_cache.is_neg()
            or k_cache.is_conj()
            or v_cache.is_conj()
            or aux_key.shape[1:3] != k_cache.shape[1:3]
            or aux_key.shape[4] != k_cache.shape[4]
            or aux_key.dtype != k_cache.dtype
            or aux_key.device != k_cache.device
            or aux_value.shape[1:3] != v_cache.shape[1:3]
            or aux_value.shape[4] != v_cache.shape[4]
            or aux_value.dtype != v_cache.dtype
            or aux_value.device != v_cache.device
        ):
            return False
        if (
            _tensors_may_overlap(aux_key, k_cache)
            or _tensors_may_overlap(aux_key, v_cache)
            or _tensors_may_overlap(aux_value, k_cache)
            or _tensors_may_overlap(aux_value, v_cache)
        ):
            return False
        for ptrs in ptr_tensors:
            if _tensors_may_overlap(ptrs, k_cache) or _tensors_may_overlap(ptrs, v_cache):
                return False
    return True


class CudaBeamStepOps:
    """Lazy wrapper around CUDA beam selection and unshared KV operators."""

    def beam_search_group(
        self,
        log_probs: Any,
        top_tokens: Any,
        top_probs: Any,
        sequence: Any,
        current_step: int,
        top_k: int,
        candidate_valid_mask: Any = None,
    ) -> Any:
        """Select ``top_k`` survivors per request with public survivor-count semantics.

        Preserves ``vllm_gr.ops.onerec_decode.beam_search_group`` semantics:
        ``top_k`` is the survivor count (which must equal ``beam_width`` on the
        fixed-width CUDA kernel), while candidate width ``K`` is derived from
        ``top_tokens.shape[1]`` and passed to ``beam_search_group_cuda``.
        """
        if candidate_valid_mask is None:
            from vllm_gr.ops.onerec_decode import _beam_search_group_cuda_dispatch

            return _beam_search_group_cuda_dispatch(
                log_probs,
                top_tokens,
                top_probs,
                sequence,
                current_step,
                top_k,
            )

        from vllm_gr.ops.cuda.beam_selection import (
            _validate_beam_inputs,
            beam_search_group_cuda,
        )
        from vllm_gr.ops.onerec_decode import UnsupportedSurvivorCountError

        _, beam_width, candidate_width, _ = _validate_beam_inputs(
            log_probs,
            top_tokens,
            top_probs,
            sequence,
            current_step,
            candidate_valid_mask,
        )
        if current_step not in (0, 1, 2):
            raise ValueError("CUDA BeamSearchGroup supports current_step 0, 1, or 2")
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an int")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if top_k != beam_width:
            raise UnsupportedSurvivorCountError(
                "CUDA beam_search_group always emits beam_width survivors; "
                f"got top_k={top_k}, beam_width={beam_width}. Narrow the width "
                "through dynamic_beam_widths/beam_state.select instead."
            )
        return beam_search_group_cuda(
            log_probs,
            top_tokens,
            top_probs,
            sequence,
            current_step,
            candidate_width,
            candidate_valid_mask,
        )

    def beam_search_group_out(self, *args: Any, **kwargs: Any) -> Any:
        """Run preallocated ``beam_search_group_cuda_out`` directly (takes ``candidate_width``)."""
        from vllm_gr.ops.cuda.beam_selection import beam_search_group_cuda_out

        return beam_search_group_cuda_out(*args, **kwargs)

    def beam_search_rec_final_select(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.cuda.beam_selection import beam_search_rec_final_select_cuda

        return beam_search_rec_final_select_cuda(*args, **kwargs)

    def beam_search_rec_final_select_out(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.cuda.beam_selection import (
            beam_search_rec_final_select_cuda_out,
        )

        return beam_search_rec_final_select_cuda_out(*args, **kwargs)

    def cache_unshared_kv(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.cuda.beam_kv_cache import cache_unshared_kv_graph

        return cache_unshared_kv_graph(*args, **kwargs)

    def select_unshared_kv(
        self,
        beam_index: Any,
        slot: int,
        unshared_key_caches: Any,
        unshared_value_caches: Any,
        decode_step: int,
        aux_key: Any = None,
        aux_value: Any = None,
        pool_key_ptrs: Any = None,
        pool_value_ptrs: Any = None,
        *,
        validate_layout: bool = True,
    ) -> None:
        """Reorder unshared KV pools in place, completing fallback if the fused fast path declines."""
        _validate_select_unshared_kv_inputs(
            beam_index,
            slot,
            unshared_key_caches,
            unshared_value_caches,
            decode_step,
            aux_key,
            aux_value,
        )
        if not unshared_key_caches or int(beam_index.shape[0]) == 0:
            return

        aux_safe = (
            aux_key is not None
            and aux_value is not None
            and _can_use_aux_staging(
                beam_index,
                aux_key,
                aux_value,
                unshared_key_caches,
                unshared_value_caches,
                decode_step,
                pool_key_ptrs=pool_key_ptrs,
                pool_value_ptrs=pool_value_ptrs,
            )
        )

        fused_strides_uniform = False
        if aux_safe and beam_index.device == unshared_key_caches[0].device:
            ref_strides = unshared_key_caches[0].stride()
            fused_strides_uniform = aux_key.stride() == aux_value.stride() and all(
                k_cache.stride() == ref_strides and v_cache.stride() == ref_strides
                for k_cache, v_cache in zip(unshared_key_caches, unshared_value_caches)
            )

        if fused_strides_uniform:
            select_unshared_kv_fused: Any = None
            try:
                from vllm_gr.ops.cuda.beam_kv_reorder import (
                    select_unshared_kv_fused as _select_unshared_kv_fused,
                )

                select_unshared_kv_fused = _select_unshared_kv_fused
            except ImportError:
                select_unshared_kv_fused = None
            if select_unshared_kv_fused is not None and select_unshared_kv_fused(
                beam_index,
                slot,
                unshared_key_caches,
                unshared_value_caches,
                decode_step,
                aux_key,
                aux_value,
                pool_key_ptrs=pool_key_ptrs,
                pool_value_ptrs=pool_value_ptrs,
                validate_layout=validate_layout,
            ):
                return

        from vllm_gr.v1.beam.reorder import select_unshared_kv as select_unshared_kv_ref

        aux_key_bufs = None
        aux_value_bufs = None
        if aux_safe:
            num_layers = len(unshared_key_caches)
            aux_key_bufs = [aux_key[layer] for layer in range(num_layers)]
            aux_value_bufs = [aux_value[layer] for layer in range(num_layers)]

        select_unshared_kv_ref(
            beam_index,
            slot,
            unshared_key_caches,
            unshared_value_caches,
            decode_step,
            aux_key_bufs=aux_key_bufs,
            aux_value_bufs=aux_value_bufs,
        )


class CudaConstraintOps:
    """Lazy wrapper around CUDA constrained and unconstrained Top-K operators."""

    def rec_constrained_topk(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.cuda.rec_constrained_topk import rec_constrained_topk_cuda

        return rec_constrained_topk_cuda(*args, **kwargs)

    def rec_constrained_topk_out(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.cuda.rec_constrained_topk import rec_constrained_topk_cuda_out

        return rec_constrained_topk_cuda_out(*args, **kwargs)

    def unconstrained_topk(
        self,
        logits: Any,
        temperatures: Any,
        top_k: int,
        *,
        scratch: Any = None,
    ) -> ConstraintOutput:
        """Select full-vocabulary top-k candidates and return a ``ConstraintOutput``."""
        import torch

        from vllm_gr.constraints.backend import ConstraintOutput

        if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or min(logits.shape) < 1:
            raise ValueError("logits must be a nonempty [rows, vocab] tensor")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        rows, vocab_size = int(logits.shape[0]), int(logits.shape[1])

        unconstrained_mod = import_module("vllm_gr.ops.cuda.unconstrained_topk")
        if scratch is None:
            scratch = unconstrained_mod.allocate_unconstrained_topk_scratch(
                rows, vocab_size, top_k, logits.device
            )
        out_token_ids = torch.empty((rows, top_k), dtype=torch.int32, device=logits.device)
        out_logprobs = torch.empty((rows, top_k), dtype=torch.float32, device=logits.device)
        out_valid_mask = torch.empty((rows, top_k), dtype=torch.bool, device=logits.device)
        out_valid_counts = torch.empty((rows,), dtype=torch.int32, device=logits.device)
        token_ids, logprobs, valid_mask, _valid_counts = unconstrained_mod.unconstrained_topk_out(
            logits,
            temperatures,
            top_k,
            scratch,
            out_token_ids,
            out_logprobs,
            out_valid_mask,
            out_valid_counts,
        )
        return ConstraintOutput(
            token_ids=token_ids,
            logprobs=logprobs,
            valid_mask=valid_mask,
        )

    def unconstrained_topk_out(self, *args: Any, **kwargs: Any) -> Any:
        """Run preallocated full-vocabulary top-k directly into caller output buffers."""
        unconstrained_mod = import_module("vllm_gr.ops.cuda.unconstrained_topk")
        return unconstrained_mod.unconstrained_topk_out(*args, **kwargs)


class CudaBeamAttnOps:
    """Lazy wrapper around CUDA beam attention execution primitives."""

    def is_available(self) -> bool:
        try:
            attn_mod = import_module("vllm_gr.v1.attention.backends.beam_attn_gpu")
            return bool(attn_mod.is_available())
        except Exception:
            return False

    def reshape_and_cache(self, *args: Any, **kwargs: Any) -> Any:
        attn_mod = import_module("vllm_gr.v1.attention.backends.beam_attn_gpu")
        return attn_mod.reshape_and_cache(*args, **kwargs)

    def prefill_attention(self, *args: Any, **kwargs: Any) -> Any:
        attn_mod = import_module("vllm_gr.v1.attention.backends.beam_attn_gpu")
        return attn_mod.prefill_attention(*args, **kwargs)

    def cascade_attention(self, *args: Any, **kwargs: Any) -> Any:
        attn_mod = import_module("vllm_gr.v1.attention.backends.beam_attn_gpu")
        return attn_mod.cascade_attention(*args, **kwargs)


@dataclass(frozen=True)
class CudaOpsBundle:
    """``GROpsBundle`` implementation for the NVIDIA CUDA backend."""

    backend_id: str = "cuda"
    capabilities: BackendCapabilities = CUDA_CAPABILITIES
    beam_step: CudaBeamStepOps = field(default_factory=CudaBeamStepOps)
    constraint: CudaConstraintOps = field(default_factory=CudaConstraintOps)
    beam_attn: CudaBeamAttnOps = field(default_factory=CudaBeamAttnOps)

    def probe(self) -> OpsProbeReport:
        return probe()


__all__ = [
    "CUDA_CAPABILITIES",
    "CudaBeamAttnOps",
    "CudaBeamStepOps",
    "CudaConstraintOps",
    "CudaOpsBundle",
    "probe",
]
