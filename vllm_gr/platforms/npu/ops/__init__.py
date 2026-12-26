# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend device operators and their native adapters."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .bundle import (
        NPU_CAPABILITIES,
        NpuBeamAttnOps,
        NpuBeamStepOps,
        NpuConstraintOps,
        NpuOpsBundle,
        probe,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "NPU_CAPABILITIES": (".bundle", "NPU_CAPABILITIES"),
    "NpuBeamAttnOps": (".bundle", "NpuBeamAttnOps"),
    "NpuBeamStepOps": (".bundle", "NpuBeamStepOps"),
    "NpuConstraintOps": (".bundle", "NpuConstraintOps"),
    "NpuOpsBundle": (".bundle", "NpuOpsBundle"),
    "probe": (".bundle", "probe"),
}


def register_ir_ops() -> str:
    # Importing layers installs both IR providers and native OOT layers.
    from .layers import IR_PROVIDER

    return IR_PROVIDER


def register_compilation_ops() -> None:
    from .. import qkv_fusion  # noqa: F401 - register the fusion op


def register_model_ops(model_type: str) -> None:
    """Register the model's operators before native model construction."""
    from vllm_gr.models import model_features

    register_ir_ops()
    register_compilation_ops()
    if model_features(model_type).unquantized_moe:
        from . import moe  # noqa: F401 - register the native OOT MoE method


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    "NPU_CAPABILITIES",
    "NpuBeamAttnOps",
    "NpuBeamStepOps",
    "NpuConstraintOps",
    "NpuOpsBundle",
    "probe",
    "register_compilation_ops",
    "register_ir_ops",
    "register_model_ops",
]
