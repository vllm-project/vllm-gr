# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Map model layers to local native KV cache groups for Scheduler and Worker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm_gr.models.beam_model_spec import (
    BeamModelSpec,
    FullAttentionLayerSpec,
    GDNLayerSpec,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


@dataclass(frozen=True, slots=True)
class BeamKVCacheLayer:
    layer_idx: int
    layer_name: str
    kv_cache_group_id: int


@dataclass(frozen=True, slots=True)
class BeamKVCacheMapping:
    full_attention_group_id: int
    full_attention_block_size: int
    layers: tuple[BeamKVCacheLayer, ...]

    @property
    def full_attention_layer_names(self) -> tuple[str, ...]:
        """Pool order follows decoder depth, independent of cache group order."""
        return tuple(
            layer.layer_name
            for layer in self.layers
            if layer.kv_cache_group_id == self.full_attention_group_id
        )


def _gdn_shapes_match(layer: GDNLayerSpec, shapes: tuple[tuple[int, ...], ...]) -> bool:
    """A native GDN slot holds both convolution history and recurrent state."""
    channels = 2 * layer.num_k_heads * layer.head_k_dim + layer.num_v_heads * layer.head_v_dim
    conv_shape = (channels, layer.conv_kernel_size - 1)
    return (
        len(shapes) == 2
        and shapes[0] in (conv_shape, conv_shape[::-1])
        and shapes[1] == (layer.num_v_heads, layer.head_v_dim, layer.head_k_dim)
    )


def get_beam_kv_cache_mapping(
    model_spec: BeamModelSpec, kv_cache_config: KVCacheConfig
) -> BeamKVCacheMapping:
    """Validate the single-rank cache mapping. Beam publishes one block table."""
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.single_type_kv_cache_manager import get_kv_cache_kind
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpecKind, MambaSpec

    groups = kv_cache_config.kv_cache_groups
    full_attention_group_id = None
    layers: dict[int, BeamKVCacheLayer] = {}
    for kv_cache_group_id, group in enumerate(groups):
        kv_cache_specs = group.kv_cache_specs
        if not kv_cache_specs or group.block_size <= 0 or group.host_resident:
            raise ValueError("Beam requires nonempty device KV groups with positive block size")
        cache_kind = get_kv_cache_kind(group.manager_config, kv_cache_specs.values())
        if cache_kind is KVCacheSpecKind.FULL_ATTENTION:
            if full_attention_group_id is not None:
                raise ValueError("Beam can publish only one full-attention block table")
            full_attention_group_id = kv_cache_group_id
        for layer_name, kv_cache_spec in kv_cache_specs.items():
            layer = model_spec.get_layer(layer_name)
            if kv_cache_spec.block_size != group.block_size:
                raise ValueError(f"Inconsistent KV cache block size for {layer_name}")
            if layer.layer_idx in layers:
                raise ValueError(f"Duplicate Beam KV cache layer: {layer_name}")
            if isinstance(layer, FullAttentionLayerSpec):
                valid = (
                    cache_kind is KVCacheSpecKind.FULL_ATTENTION
                    and isinstance(kv_cache_spec, AttentionSpec)
                    and kv_cache_spec.num_kv_heads == layer.total_num_kv_heads
                    and kv_cache_spec.head_size == kv_cache_spec.head_size_v == layer.head_size
                )
            else:
                valid = (
                    isinstance(layer, GDNLayerSpec)
                    and cache_kind is KVCacheSpecKind.MAMBA
                    and isinstance(kv_cache_spec, MambaSpec)
                    and kv_cache_spec.mamba_type is MambaAttentionBackendEnum.GDN_ATTN
                    and _gdn_shapes_match(layer, kv_cache_spec.shapes)
                )
            if not valid:
                raise ValueError(f"Unexpected KV cache spec for {layer_name}")
            layers[layer.layer_idx] = BeamKVCacheLayer(
                layer.layer_idx, layer_name, kv_cache_group_id
            )

    if full_attention_group_id is None or len(layers) != len(model_spec.layers):
        raise ValueError("Incomplete Beam KV cache mapping")
    return BeamKVCacheMapping(
        full_attention_group_id=full_attention_group_id,
        full_attention_block_size=groups[full_attention_group_id].block_size,
        layers=tuple(layers[i] for i in range(len(layers))),
    )
