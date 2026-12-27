# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Model-wide layer dimensions used by Beam before device cache allocation."""

import re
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
    variant: str | None
    layers: tuple[BeamLayerSpec, ...]

    def get_layer(self, layer_name: str) -> BeamLayerSpec:
        """Resolve the decoder index without importing the model implementation."""
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", layer_name)
        if match is None or (layer_idx := int(match[1])) >= len(self.layers):
            raise ValueError(f"Unknown Beam decoder layer: {layer_name}")
        return self.layers[layer_idx]
