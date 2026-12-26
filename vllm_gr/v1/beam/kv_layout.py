# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve the native Qwen3.5 cache groups shared by Scheduler and Worker."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheGroup


@dataclass(frozen=True, slots=True)
class Qwen35KVLayout:
    dense_index: int
    block_size: int
    dense_layers: tuple[str, ...]
    gdn_layers: tuple[str, ...]


def resolve_qwen35_layout(groups: Sequence[KVCacheGroup]) -> Qwen35KVLayout:
    """Order the six Beam KV pools by decoder depth, independent of group order."""
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.single_type_kv_cache_manager import get_kv_cache_kind
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpecKind, MambaSpec

    dense_index = None
    dense: dict[int, str] = {}
    gdn: dict[int, str] = {}
    for index, group in enumerate(groups):
        specs = group.kv_cache_specs
        if not specs or group.block_size <= 0 or group.host_resident:
            raise ValueError("Qwen3.5 requires nonempty device KV groups")
        kind = get_kv_cache_kind(group.manager_config, specs.values())
        if kind is KVCacheSpecKind.FULL_ATTENTION and dense_index is None:
            dense_index = index
        elif kind is not KVCacheSpecKind.MAMBA:
            raise ValueError("Qwen3.5 requires one full-attention group and GDN groups")
        for name, spec in specs.items():
            layer = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            if layer is None or spec.block_size != group.block_size:
                raise ValueError(f"Invalid Qwen3.5 KV layer or block size: {name}")
            number = int(layer[1])
            if number in dense or number in gdn:
                raise ValueError(f"Duplicate Qwen3.5 KV layer: {name}")
            if kind is KVCacheSpecKind.FULL_ATTENTION and type(spec) is AttentionSpec:
                dense[number] = name
            elif (
                kind is KVCacheSpecKind.MAMBA
                and isinstance(spec, MambaSpec)
                and spec.mamba_type is MambaAttentionBackendEnum.GDN_ATTN
            ):
                gdn[number] = name
            else:
                raise ValueError(f"Unexpected Qwen3.5 KV spec for {name}")

    if (
        dense_index is None
        or set(dense) != set(range(3, 24, 4))
        or set(dense) | set(gdn) != set(range(24))
    ):
        raise ValueError("Qwen3.5 requires six full-attention layers and 18 GDN layers")
    return Qwen35KVLayout(
        dense_index,
        groups[dense_index].block_size,
        tuple(dense[i] for i in sorted(dense)),
        tuple(gdn[i] for i in sorted(gdn)),
    )
