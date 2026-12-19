# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve the same model adapter during admission and worker startup."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_MODEL_ADAPTERS = {"Qwen3ForCausalLM": ".models.qwen3"}


def get_adapter(config: VllmConfig) -> ModuleType:
    hf = getattr(config.model_config, "hf_config", None)
    architectures = getattr(hf, "architectures", None)
    if (
        not isinstance(architectures, list)
        or len(architectures) != 1
        or not isinstance(architectures[0], str)
        or architectures[0] not in _MODEL_ADAPTERS
    ):
        raise ValueError(f"Unsupported Ascend MXFP Beam architecture: {architectures!r}")
    return import_module(_MODEL_ADAPTERS[architectures[0]], __package__)
