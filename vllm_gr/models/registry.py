# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Registration and execution classification for vLLM-GR models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from vllm_gr.models.config.hstu import HSTUConfig


@dataclass(frozen=True)
class ModelRegistration:
    config_cls: type
    architectures: dict[str, str]
    attention_backends: dict[str, str] = field(default_factory=dict)


RANKING_ARCHITECTURES = frozenset({"HSTUForCausalLM"})


MODEL_REGISTRY = {
    "hstu": ModelRegistration(
        config_cls=HSTUConfig,
        architectures={
            "HSTUForCausalLM": "vllm_gr.models.model.hstu:HSTUForCausalLM",
        },
        attention_backends={
            "cuda": ("vllm_gr.v1.attention.backends.cuda.hstu_attn.CudaHSTUAttentionBackend"),
            "ascend": ("vllm_gr.v1.attention.backends.ascend.hstu_attn.AscendHSTUAttentionBackend"),
        },
    ),
}


def model_registration(vllm_config: object | None) -> ModelRegistration | None:
    """Resolve shared config and platform capabilities by model_type."""

    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    model_type = getattr(hf_config, "model_type", None)
    if not isinstance(model_type, str):
        return None
    return MODEL_REGISTRY.get(model_type)


def _resolved_architecture(vllm_config: object | None) -> str | None:
    model_config = getattr(vllm_config, "model_config", None)
    architecture = getattr(model_config, "architecture", None)
    if architecture:
        return architecture

    hf_config = getattr(model_config, "hf_config", None)
    architectures = getattr(hf_config, "architectures", None) or ()
    return architectures[0] if architectures else None


def ranking_model_registration(
    vllm_config: object | None,
) -> ModelRegistration | None:
    """Return the model registration when the resolved architecture ranks."""
    registration = model_registration(vllm_config)
    architecture = _resolved_architecture(vllm_config)
    if registration is None or architecture not in registration.architectures:
        return None
    return registration if architecture in RANKING_ARCHITECTURES else None


def ranking_gr_model(vllm_config: object | None) -> bool:
    """Return whether the loaded model uses the vLLM-GR ranking lifecycle."""
    return ranking_model_registration(vllm_config) is not None


def ranking_model_requested_from_config(config: Mapping[str, object]) -> bool:
    """Classify a raw model config before vLLM resolves its architecture."""

    architectures = config.get("architectures")
    if not isinstance(architectures, list) or not architectures:
        return False
    return architectures[0] in RANKING_ARCHITECTURES


def get_model_attention_backend(vllm_config: object) -> type:
    """Resolve a registered model's backend for the active device."""
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from vllm_gr.platforms import get_current_gr_platform

    registration = model_registration(vllm_config)
    if registration is None:
        raise ValueError("The loaded model has no vLLM-GR registration")
    platform = get_current_gr_platform()
    path = registration.attention_backends.get(platform.backend_id)
    if path is None:
        raise RuntimeError(f"{platform.backend_id} has no registered attention backend")
    backend = resolve_obj_by_qualname(path)
    if not isinstance(backend, type):
        raise TypeError(f"Registered attention backend {path!r} is not a class")
    return backend


def register_ranking_gr_models() -> None:
    """Register GR models through the public Transformers and vLLM APIs."""

    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry

    supported_architectures = ModelRegistry.get_supported_archs()
    for model_type, registration in MODEL_REGISTRY.items():
        AutoConfig.register(model_type, registration.config_cls, exist_ok=True)
        for architecture, model_path in registration.architectures.items():
            if architecture in supported_architectures:
                continue
            ModelRegistry.register_model(architecture, model_path)
