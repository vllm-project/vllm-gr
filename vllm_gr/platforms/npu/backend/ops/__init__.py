# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend device operators and their native adapters."""


def register_ir_ops() -> str:
    # Importing layers installs both IR providers and native OOT layers.
    from .layers import IR_PROVIDER

    return IR_PROVIDER


def register_compilation_ops() -> None:
    from ..compilation import qkv_fusion  # noqa: F401 - register the fusion op


def register_model_ops(model_type: str) -> None:
    """Register the model's operators before native model construction."""
    register_ir_ops()
    register_compilation_ops()
    if model_type == "qwen3_moe":
        from . import moe  # noqa: F401 - register the native OOT MoE method
