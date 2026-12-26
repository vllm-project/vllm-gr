# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Hardware-neutral operator bundle contracts and capability probe types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from vllm_gr.constraints.backend import ConstraintOutput


@dataclass(frozen=True)
class BackendCapabilities:
    """Hardware-neutral capability flags advertised by a GR ops bundle."""

    supports_beam_attn: bool
    supports_beam_step: bool
    supports_constrained_topk: bool
    supports_unconstrained_topk: bool
    supports_graph_capture: bool
    supports_stream_core_limits: bool
    kv_layouts: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpsProbeReport:
    """Structured probe output from ``GROpsBundle.probe()``."""

    backend_id: str
    available: bool
    capabilities: BackendCapabilities
    details: dict[str, str] = field(default_factory=dict)
    errors: tuple[str, ...] = ()

    def to_env_report(self) -> dict[str, str]:
        """Format probe state as flat string pairs for ``check-env`` SSOT output."""
        caps = self.capabilities
        enabled = ",".join(
            name
            for name, flag in (
                ("beam_attn", caps.supports_beam_attn),
                ("beam_step", caps.supports_beam_step),
                ("constrained_topk", caps.supports_constrained_topk),
                ("unconstrained_topk", caps.supports_unconstrained_topk),
                ("graph_capture", caps.supports_graph_capture),
                ("stream_core_limits", caps.supports_stream_core_limits),
            )
            if flag
        )
        report: dict[str, str] = {
            "ops_backend": self.backend_id,
            "ops_available": "true" if self.available else "false",
            "ops_capabilities": enabled or "none",
            "ops_kv_layouts": ",".join(caps.kv_layouts) or "none",
        }
        for key, value in sorted(self.details.items()):
            field_key = f"ops_{key}"
            if field_key not in report:
                report[field_key] = str(value)
        if self.errors:
            report["ops_errors"] = "; ".join(self.errors)
        return report

    def require_available(self) -> None:
        """Raise ``RuntimeError`` when the probed ops bundle is unavailable."""
        if self.available:
            return
        reason = "; ".join(self.errors) if self.errors else "no additional details"
        raise RuntimeError(f"Ops bundle for backend {self.backend_id!r} is unavailable: {reason}")


@runtime_checkable
class BeamStepOps(Protocol):
    """Coarse macro-op contract for beam selection and unshared KV updates."""

    def beam_search_group(self, *args: Any, **kwargs: Any) -> Any:
        """Select ``top_k`` survivors per request (distinct from candidate width ``K``)."""
        ...

    def beam_search_rec_final_select(self, *args: Any, **kwargs: Any) -> Any: ...

    def cache_unshared_kv(self, *args: Any, **kwargs: Any) -> Any: ...

    def select_unshared_kv(self, *args: Any, **kwargs: Any) -> None:
        """Complete the in-place unshared KV reorder and return ``None``.

        Implementations with an optional fast path must complete the fallback
        reorder before returning rather than silently returning ``False`` with
        stale caches.
        """
        ...


@runtime_checkable
class ConstraintOps(Protocol):
    """Coarse macro-op contract for constrained and unconstrained top-k."""

    def rec_constrained_topk(self, *args: Any, **kwargs: Any) -> Any: ...

    def unconstrained_topk(
        self,
        logits: Any,
        temperatures: Any,
        top_k: int,
    ) -> ConstraintOutput:
        """Select full-vocabulary top-k candidates and return a ``ConstraintOutput``."""
        ...


@runtime_checkable
class BeamAttnOps(Protocol):
    """Coarse macro-op contract for beam attention execution."""

    def is_available(self) -> bool: ...

    def reshape_and_cache(self, *args: Any, **kwargs: Any) -> Any: ...

    def prefill_attention(self, *args: Any, **kwargs: Any) -> Any: ...

    def cascade_attention(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class GROpsBundle(Protocol):
    """Coarse operator bundle exposed by one GR backend."""

    @property
    def backend_id(self) -> str: ...

    @property
    def capabilities(self) -> BackendCapabilities: ...

    def probe(self) -> OpsProbeReport: ...

    @property
    def beam_step(self) -> BeamStepOps: ...

    @property
    def constraint(self) -> ConstraintOps: ...

    @property
    def beam_attn(self) -> BeamAttnOps: ...


@runtime_checkable
class OpsBundleProvider(Protocol):
    """Optional capability protocol for GR platforms exposing a ``GROpsBundle``."""

    def get_ops_bundle(self) -> GROpsBundle: ...


__all__ = [
    "BackendCapabilities",
    "BeamAttnOps",
    "BeamStepOps",
    "ConstraintOps",
    "GROpsBundle",
    "OpsBundleProvider",
    "OpsProbeReport",
]
