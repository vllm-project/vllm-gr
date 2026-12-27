# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Model-wide layer dimensions used by Beam before device cache allocation."""

from dataclasses import dataclass
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class FullAttentionLayerSpec:
    layer_idx: int
    total_num_attention_heads: int
    total_num_kv_heads: int
    head_size: int


@dataclass(frozen=True, slots=True)
class GDNLayerSpec:
    layer_idx: int
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel_size: int


BeamLayerSpec: TypeAlias = FullAttentionLayerSpec | GDNLayerSpec


@dataclass(frozen=True, slots=True)
class BeamModelSpec:
    architecture: str
    text_model_type: str
    is_moe: bool
    layers: tuple[BeamLayerSpec, ...]

    def get_layer(self, layer_name: str) -> BeamLayerSpec:
        """Use the same layer numbering as the native decoder and Beam attention."""
        from vllm.model_executor.models.utils import extract_layer_index

        try:
            layer_idx = extract_layer_index(layer_name)
        except (AssertionError, IndexError) as exc:
            raise ValueError(f"Unknown Beam decoder layer: {layer_name}") from exc
        if not 0 <= layer_idx < len(self.layers):
            raise ValueError(f"Unknown Beam decoder layer: {layer_name}")
        return self.layers[layer_idx]
