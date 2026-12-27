# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Eligibility for the Qwen3.5-0.8B text-only hybrid prefill path."""

from typing import Any

_LAYERS = ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 6
_GEOMETRY = {
    "num_hidden_layers": 24,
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


def is_qwen35_hybrid(vllm_config: Any) -> bool:
    """Recognize the validated dense decoder and its language-only multimodal wrapper."""
    model = getattr(vllm_config, "model_config", None)
    if not getattr(model, "is_hybrid", False) or getattr(model, "is_encoder_decoder", False):
        return False
    architecture = getattr(model, "architecture", None)
    if architecture == "Qwen3_5ForConditionalGeneration":
        mm = getattr(model, "multimodal_config", None)
        if not getattr(mm, "language_model_only", False) or getattr(mm, "mm_encoder_only", False):
            return False
    elif architecture != "Qwen3_5ForCausalLM" or getattr(model, "is_multimodal_model", False):
        return False

    text = getattr(model, "hf_text_config", None)
    return (
        getattr(text, "model_type", None) == "qwen3_5_text"
        and tuple(getattr(text, "layer_types", ()) or ()) == _LAYERS
        and all(getattr(text, name, None) == value for name, value in _GEOMETRY.items())
    )
