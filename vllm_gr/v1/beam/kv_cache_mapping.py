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
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpecKind

    from vllm_gr.v1.beam.admission import GDNStateOwner


@dataclass(frozen=True, slots=True)
class BeamKVCacheLayer:
    layer_idx: int
    layer_name: str
    kv_cache_group_id: int


@dataclass(frozen=True, slots=True)
class BeamKVCacheGroup:
    kind: KVCacheSpecKind
    block_size: int
    layer_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BeamKVCacheMapping:
    """Native pages in decoder order.

    ``layers`` is compact and omits session-owned GDN layers. Use ``get_layer``
    to look up a decoder index, including the indices in each cache group.
    """

    full_attention_group_id: int
    groups: tuple[BeamKVCacheGroup, ...]
    layers: tuple[BeamKVCacheLayer, ...]

    def get_layer(self, layer_idx: int) -> BeamKVCacheLayer | None:
        """Return the native entry for a decoder layer, or None if it has no page."""
        return next((layer for layer in self.layers if layer.layer_idx == layer_idx), None)

    @property
    def full_attention_block_size(self) -> int:
        return self.groups[self.full_attention_group_id].block_size

    @property
    def full_attention_layer_names(self) -> tuple[str, ...]:
        """Pool order follows decoder depth, independent of cache group order."""
        return tuple(
            layer.layer_name
            for layer in self.layers
            if layer.kv_cache_group_id == self.full_attention_group_id
        )


def get_beam_kv_cache_mapping(
    model_spec: BeamModelSpec,
    kv_cache_config: KVCacheConfig,
    *,
    gdn_state_owner: GDNStateOwner = "native",
) -> BeamKVCacheMapping:
    """Require native pages for all attention layers and any native-owned GDN layers."""
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.single_type_kv_cache_manager import get_kv_cache_kind
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpecKind, MambaSpec

    if gdn_state_owner not in ("native", "session"):
        raise ValueError(f"Unknown GDN state owner: {gdn_state_owner}")
    expected = {
        layer.layer_idx
        for layer in model_spec.layers
        if gdn_state_owner == "native" or isinstance(layer, FullAttentionLayerSpec)
    }
    groups: list[BeamKVCacheGroup] = []
    full_attention_group_id = None
    layers: dict[int, BeamKVCacheLayer] = {}
    for kv_cache_group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        kv_cache_specs = group.kv_cache_specs
        if not kv_cache_specs or group.block_size <= 0 or group.host_resident:
            raise ValueError("Beam requires nonempty device KV groups with positive block size")
        cache_kind = get_kv_cache_kind(group.manager_config, kv_cache_specs.values())
        if cache_kind is KVCacheSpecKind.FULL_ATTENTION:
            if full_attention_group_id is not None:
                raise ValueError("Beam can publish only one full-attention block table")
            full_attention_group_id = kv_cache_group_id
        layer_indices = []
        for layer_name, kv_cache_spec in kv_cache_specs.items():
            layer = model_spec.get_layer(layer_name)
            if layer.layer_idx not in expected:
                raise ValueError(f"Unexpected Beam KV cache layer: {layer_name}")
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
                    and kv_cache_spec.shapes
                    == MambaStateShapeCalculator.gated_delta_net_state_shape(
                        tp_world_size=1,
                        num_k_heads=layer.num_k_heads,
                        num_v_heads=layer.num_v_heads,
                        head_k_dim=layer.head_k_dim,
                        head_v_dim=layer.head_v_dim,
                        conv_kernel_size=layer.conv_kernel_size,
                    )
                )
            if not valid:
                raise ValueError(f"Unexpected KV cache spec for {layer_name}")
            layers[layer.layer_idx] = BeamKVCacheLayer(
                layer.layer_idx, layer_name, kv_cache_group_id
            )
            layer_indices.append(layer.layer_idx)
        # Native block IDs are positional across groups. Only layer order within a group
        # can differ between the Scheduler and Worker.
        groups.append(BeamKVCacheGroup(cache_kind, group.block_size, tuple(sorted(layer_indices))))

    if full_attention_group_id is None or len(layers) != len(expected):
        raise ValueError("Incomplete Beam KV cache mapping")
    return BeamKVCacheMapping(
        full_attention_group_id=full_attention_group_id,
        groups=tuple(groups),
        layers=tuple(layers[i] for i in sorted(layers)),
    )
