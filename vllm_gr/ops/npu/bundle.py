# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend NPU operator bundle with CPU-safe probing and lazy vendor imports."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

from vllm_gr.ops.contracts import (
    BackendCapabilities,
    OpsProbeReport,
)

NPU_CAPABILITIES = BackendCapabilities(
    supports_beam_attn=True,
    supports_beam_step=True,
    supports_constrained_topk=True,
    supports_unconstrained_topk=True,
    supports_graph_capture=True,
    supports_stream_core_limits=True,
    kv_layouts=("paged_shared+contiguous_unshared", "nz_or_nd"),
)


def probe() -> OpsProbeReport:
    """Probe Ascend NPU runtime, Triton-Ascend, xLLM ops, and stream limits safely."""
    details: dict[str, str] = {}
    errors: list[str] = []

    torch_npu_mod: Any = None
    torch_npu_imported = False
    npu_available = False
    try:
        torch_npu_mod = import_module("torch_npu")
        torch_npu_imported = True
        npu_ns = getattr(torch_npu_mod, "npu", None)
        is_avail = getattr(npu_ns, "is_available", None)
        npu_available = bool(callable(is_avail) and is_avail())
        if npu_available:
            device_count_fn = getattr(npu_ns, "device_count", None)
            count = int(device_count_fn()) if callable(device_count_fn) else 1
            details["torch_npu"] = f"available (devices={count})"
        else:
            details["torch_npu"] = "imported (device unavailable)"
            errors.append("torch_npu.npu.is_available() is False")
    except Exception as exc:
        details["torch_npu"] = "unavailable"
        errors.append(f"torch_npu unavailable: {exc}")

    triton_ascend_available = False
    try:
        import_module("triton._C.libtriton.ascend")
        triton_ascend_available = True
        details["triton_ascend"] = "available"
    except Exception as exc:
        details["triton_ascend"] = "unavailable"
        errors.append(f"triton._C.libtriton.ascend unavailable: {exc}")

    beam_ops_available = False
    try:
        beam_ops_mod = import_module("vllm_gr.ops.npu.beam_ops")
        beam_ops_available = bool(beam_ops_mod.is_available())
        if beam_ops_available:
            details["beam_ops"] = "available"
        else:
            reason_fn = getattr(beam_ops_mod, "unavailable_reason", None)
            reason = str(reason_fn()) if callable(reason_fn) else "unavailable"
            details["beam_ops"] = f"unavailable ({reason})"
    except Exception as exc:
        details["beam_ops"] = f"unavailable ({type(exc).__name__})"

    rec_topk_available = False
    try:
        rec_topk_mod = import_module("vllm_gr.ops.npu.rec_constrained_topk")
        rec_topk_available = bool(rec_topk_mod.is_available())
        if rec_topk_available:
            details["rec_constrained_topk"] = "available"
        else:
            reason_fn = getattr(rec_topk_mod, "unavailable_reason", None)
            reason = str(reason_fn()) if callable(reason_fn) else "unavailable"
            details["rec_constrained_topk"] = f"unavailable ({reason})"
    except Exception as exc:
        details["rec_constrained_topk"] = f"unavailable ({type(exc).__name__})"

    stream_limit_available = False
    if torch_npu_imported and torch_npu_mod is not None:
        npu_ns = getattr(torch_npu_mod, "npu", None)
        stream_limit_fn = getattr(npu_ns, "set_stream_limit", None)
        if not callable(stream_limit_fn):
            try:
                torch_mod = import_module("torch")
                stream_limit_fn = getattr(getattr(torch_mod, "npu", None), "set_stream_limit", None)
            except Exception:
                stream_limit_fn = None
        stream_limit_available = callable(stream_limit_fn)
    details["stream_core_limits"] = "available" if stream_limit_available else "unavailable"

    available = torch_npu_imported and npu_available and triton_ascend_available
    capabilities = BackendCapabilities(
        supports_beam_attn=available,
        supports_beam_step=available and beam_ops_available,
        supports_constrained_topk=available and rec_topk_available,
        supports_unconstrained_topk=available,
        supports_graph_capture=available,
        supports_stream_core_limits=stream_limit_available,
        kv_layouts=NPU_CAPABILITIES.kv_layouts,
    )
    return OpsProbeReport(
        backend_id="ascend",
        available=available,
        capabilities=capabilities,
        details=details,
        errors=tuple(errors),
    )


class NpuBeamStepOps:
    """Lazy wrapper around Ascend NPU beam selection and unshared KV operators."""

    def beam_search_group(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.npu.beam_ops import beam_search_group

        return beam_search_group(*args, **kwargs)

    def beam_search_rec_final_select(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.npu.beam_ops import beam_search_rec_final_select

        return beam_search_rec_final_select(*args, **kwargs)

    def cache_unshared_kv(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.npu.beam_ops import cache_unshared_kv

        return cache_unshared_kv(*args, **kwargs)

    def select_unshared_kv(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.npu.beam_ops import select_unshared_kv

        return select_unshared_kv(*args, **kwargs)


class NpuConstraintOps:
    """Lazy wrapper around Ascend NPU constrained and unconstrained Top-K ops."""

    def rec_constrained_topk(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.npu.rec_constrained_topk import rec_constrained_topk_npu

        return rec_constrained_topk_npu(*args, **kwargs)

    def unconstrained_topk(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.npu.unconstrained_topk import select_unconstrained_candidates

        return select_unconstrained_candidates(*args, **kwargs)


class NpuBeamAttnOps:
    """Lazy wrapper around Ascend NPU beam attention execution primitives."""

    def is_available(self) -> bool:
        try:
            attn_mod = import_module("vllm_gr.v1.attention.backends.beam_attn_npu")
            return bool(attn_mod.is_available())
        except Exception:
            return False

    def reshape_and_cache(self, *args: Any, **kwargs: Any) -> Any:
        attn_mod = import_module("vllm_gr.v1.attention.backends.beam_attn_npu")
        return attn_mod.reshape_and_cache(*args, **kwargs)

    def prefill_attention(self, *args: Any, **kwargs: Any) -> Any:
        attn_mod = import_module("vllm_gr.v1.attention.backends.beam_attn_npu")
        return attn_mod.prefill_attention(*args, **kwargs)

    def cascade_attention(self, *args: Any, **kwargs: Any) -> Any:
        attn_mod = import_module("vllm_gr.v1.attention.backends.beam_attn_npu")
        return attn_mod.cascade_attention(*args, **kwargs)

    def x_attention(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.npu.beam_ops import x_attention

        return x_attention(*args, **kwargs)


@dataclass(frozen=True)
class NpuOpsBundle:
    """``GROpsBundle`` implementation for the Ascend NPU backend."""

    backend_id: str = "ascend"
    capabilities: BackendCapabilities = NPU_CAPABILITIES
    beam_step: NpuBeamStepOps = field(default_factory=NpuBeamStepOps)
    constraint: NpuConstraintOps = field(default_factory=NpuConstraintOps)
    beam_attn: NpuBeamAttnOps = field(default_factory=NpuBeamAttnOps)

    def probe(self) -> OpsProbeReport:
        return probe()


__all__ = [
    "NPU_CAPABILITIES",
    "NpuBeamAttnOps",
    "NpuBeamStepOps",
    "NpuConstraintOps",
    "NpuOpsBundle",
    "probe",
]
