# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 text decoder layer specifications for Beam."""

from typing import Any

from .beam_model_spec import (
    BeamLayerSpec,
    BeamModelSpec,
    FullAttentionLayerSpec,
    GDNLayerSpec,
)

TEXT_MODEL_TYPES = {
    "Qwen3_5ForCausalLM": "qwen3_5_text",
    "Qwen3_5ForConditionalGeneration": "qwen3_5_text",
    "Qwen3_5MoeForCausalLM": "qwen3_5_moe_text",
    "Qwen3_5MoeForConditionalGeneration": "qwen3_5_moe_text",
}

QWEN3_5_0_8B = "qwen3_5_0_8b"
_QWEN3_5_0_8B_LAYER_TYPES = (("linear_attention",) * 3 + ("full_attention",)) * 6
_QWEN3_5_0_8B_DIMENSIONS = {
    "hidden_size": 1024,
    "intermediate_size": 3584,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 16,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
}


def _dimension(config: Any, name: str) -> int:
    value = getattr(config, name, None)
    if type(value) is not int or value <= 0:
        raise ValueError(f"Qwen3.5 requires a positive integer for {name}")
    return value


def get_beam_model_spec(model_config: Any) -> BeamModelSpec:
    """Describe both dense and MoE decoders. Only exact known shapes get a variant."""
    architecture = model_config.architecture
    if architecture.endswith("ForConditionalGeneration"):
        multimodal_config = getattr(model_config, "multimodal_config", None)
        if not getattr(multimodal_config, "language_model_only", False) or getattr(
            multimodal_config, "mm_encoder_only", False
        ):
            raise ValueError("Qwen3.5 Beam requires language_model_only=True")
    elif getattr(model_config, "is_multimodal_model", False):
        raise ValueError("Qwen3.5 Beam requires a text decoder")

    text_config = getattr(model_config, "hf_text_config", None)
    text_model_type = TEXT_MODEL_TYPES[architecture]
    if text_config is None or getattr(text_config, "model_type", None) != text_model_type:
        raise ValueError(f"Qwen3.5 {architecture} requires {text_model_type}")
    layer_types = getattr(text_config, "layer_types", None)
    if (
        not isinstance(layer_types, (tuple, list))
        or len(layer_types) != _dimension(text_config, "num_hidden_layers")
        or set(layer_types) != {"full_attention", "linear_attention"}
    ):
        raise ValueError("Invalid Qwen3.5 hybrid layer_types")

    model_arch_config = getattr(model_config, "model_arch_config", None)
    is_moe = text_model_type == "qwen3_5_moe_text"
    if getattr(model_config, "is_moe", is_moe) != is_moe:
        raise ValueError(f"Qwen3.5 MoE configuration conflicts with {architecture}")
    matches_0_8b = (
        not is_moe
        and tuple(layer_types) == _QWEN3_5_0_8B_LAYER_TYPES
        and all(
            getattr(text_config, name, None) == value
            for name, value in _QWEN3_5_0_8B_DIMENSIONS.items()
        )
    )
    layers: list[BeamLayerSpec] = []
    for layer_idx, layer_type in enumerate(layer_types):
        if layer_type == "linear_attention":
            layers.append(
                GDNLayerSpec(
                    layer_idx,
                    _dimension(text_config, "linear_num_key_heads"),
                    _dimension(text_config, "linear_num_value_heads"),
                    _dimension(text_config, "linear_key_head_dim"),
                    _dimension(text_config, "linear_value_head_dim"),
                    _dimension(text_config, "linear_conv_kernel_dim"),
                )
            )
        else:
            # Respect vLLM's per-layer overrides even when the HF defaults match.
            if model_arch_config is None:
                num_attention_heads = _dimension(text_config, "num_attention_heads")
                num_kv_heads = _dimension(text_config, "num_key_value_heads")
                head_size = _dimension(text_config, "head_dim")
            else:
                layer = model_arch_config[layer_idx]
                num_attention_heads = _dimension(layer, "total_num_attention_heads")
                num_kv_heads = _dimension(layer, "total_num_kv_heads")
                head_size = _dimension(layer, "head_size")
                if matches_0_8b and (num_attention_heads, num_kv_heads, head_size) != (
                    text_config.num_attention_heads,
                    text_config.num_key_value_heads,
                    text_config.head_dim,
                ):
                    matches_0_8b = False
            layers.append(
                FullAttentionLayerSpec(layer_idx, num_attention_heads, num_kv_heads, head_size)
            )

    return BeamModelSpec(
        architecture=architecture,
        text_model_type=text_model_type,
        is_moe=is_moe,
        variant=QWEN3_5_0_8B if matches_0_8b else None,
        layers=tuple(layers),
    )
