# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend Beam quantization entry points."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .mxfp import validate_config
from .registry import get_adapter

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import VllmConfig


def validate_mxfp_beam(config: VllmConfig) -> None:
    adapter = get_adapter(config)
    fmt = validate_config(config)
    adapter.validate_checkpoint(config, fmt)


def prepare_quantized_model(model: Module, config: VllmConfig) -> None:
    """Validate the worker snapshot and all consumers before replacing any modules."""
    from vllm_ascend.device.device_config import is_950

    if not is_950():
        raise ValueError("MXFP Beam requires an Ascend 950 device")
    adapter = get_adapter(config)
    fmt = validate_config(config)
    adapter.validate_checkpoint(config, fmt)
    adapter.validate_loaded_model(model, config, fmt)
    adapter.apply_fusions(model, fmt)
