# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA operator bundle with CPU-safe probing and lazy vendor/kernel imports."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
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


class CudaBeamStepOps:
    """Lazy wrapper around CUDA beam selection and unshared KV operators."""

    def beam_search_group(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.cuda.beam_selection import beam_search_group_cuda

        return beam_search_group_cuda(*args, **kwargs)

    def beam_search_group_out(self, *args: Any, **kwargs: Any) -> Any:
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

    def select_unshared_kv(self, *args: Any, **kwargs: Any) -> Any:
        from vllm_gr.ops.cuda.beam_kv_reorder import select_unshared_kv_fused

        return select_unshared_kv_fused(*args, **kwargs)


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
