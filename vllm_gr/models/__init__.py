# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Model-specific eligibility, independent of device and tensor constraints."""

from typing import Any, NamedTuple

from . import qwen3


class ProjectionCapabilities(NamedTuple):
    direct_head: bool = False
    indexed_stage: bool = False
    piecewise_capture: bool = False


_DENSE = ProjectionCapabilities(direct_head=True, indexed_stage=True, piecewise_capture=True)
_INDEXED = ProjectionCapabilities(indexed_stage=True)
_NATIVE_ONLY = ProjectionCapabilities()


def projection_capabilities(model: Any) -> ProjectionCapabilities:
    """Only bypass compute_logits for a verified, unmodified implementation."""
    if qwen3.uses_native_qwen3_logits(model):
        return _DENSE
    if qwen3.uses_native_qwen3_moe_logits(model):
        return _INDEXED
    return _NATIVE_ONLY


def supports_transposed_head(hf_config: Any) -> bool:
    """The cached layout also requires a validated checkpoint architecture."""
    return getattr(hf_config, "architectures", None) == ["Qwen3ForCausalLM"]


class ModelFeatures(NamedTuple):
    preserve_bf16_rounding: bool = False
    fused_qkv: bool = False
    unquantized_moe: bool = False


_DEFAULT_FEATURES = ModelFeatures()
_FEATURES = {
    "qwen3": ModelFeatures(preserve_bf16_rounding=True, fused_qkv=True),
    "qwen3_moe": ModelFeatures(fused_qkv=True, unquantized_moe=True),
    # Qwen3.5 uses the native MoE method but not the 128-wide QKV fusion.
    "qwen3_5_moe": ModelFeatures(unquantized_moe=True),
}


def model_features(model_type: str) -> ModelFeatures:
    """Pre-load choices only. Never authorize a logits bypass from config."""
    return _FEATURES.get(model_type, _DEFAULT_FEATURES)


def is_qwen35_moe_text(model: Any) -> bool:
    """Recognize the Qwen3.5 MoE wrapper with all media inputs disabled."""
    hf = getattr(model, "hf_config", None)
    text = getattr(model, "hf_text_config", hf)
    mm = getattr(model, "multimodal_config", None)
    # vLLM retains the wrapper flag even when media inputs are disabled.
    return (
        getattr(hf, "model_type", None) == "qwen3_5_moe"
        and getattr(text, "model_type", None) == "qwen3_5_moe_text"
        and not getattr(model, "is_encoder_decoder", False)
        and mm is not None
        and not mm.mm_encoder_only
        and not mm.enable_mm_embeds
        and all(mm.get_limit_per_prompt(kind) == 0 for kind in ("image", "video"))
    )
