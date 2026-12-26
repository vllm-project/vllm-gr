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
    qk_norm: bool = False


_DEFAULT_FEATURES = ModelFeatures()
_FEATURES = {
    "qwen2": ModelFeatures(preserve_bf16_rounding=True),
    "qwen3": ModelFeatures(preserve_bf16_rounding=True, fused_qkv=True, qk_norm=True),
    # Qwen3-MoE has Q/K norm too. qk_norm is only read together with
    # preserve_bf16_rounding, which this model does not set.
    "qwen3_moe": ModelFeatures(fused_qkv=True, unquantized_moe=True),
}


def model_features(model_type: str) -> ModelFeatures:
    """Pre-load choices only. Never authorize a logits bypass from config."""
    return _FEATURES.get(model_type, _DEFAULT_FEATURES)
