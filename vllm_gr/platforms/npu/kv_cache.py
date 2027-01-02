# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""NPU physical KV storage; native vLLM owns all logical block allocation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig


def _validate_group_layout(config: KVCacheConfig) -> AttentionSpec:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

    from .attention import AscendAttentionBackend

    if len(config.kv_cache_groups) != 1:
        raise NotImplementedError("Ascend V2 requires one homogeneous KV cache group")
    group = config.kv_cache_groups[0]
    specs = group.kv_cache_specs
    spec = next(iter(specs.values()), None)
    if (
        group.manager_cls is not FullAttentionManager
        or group.host_resident
        or type(spec) is not AttentionSpec
        or spec.cache_role is not None
        or spec.tokens_per_state != 1
        or spec.kv_quant_mode != KVQuantMode.NONE
        or spec.num_head_slots is not None
        or spec.state_content_bytes is not None
        or any(layer != spec for layer in specs.values())
    ):
        raise NotImplementedError("Ascend V2 requires homogeneous full decoder attention")
    if (
        config.kv_cache_layout not in (None, "LBNHC")
        or group.block_size != 128
        or spec.block_size != 128
        or spec.num_kv_heads <= 0
        or spec.head_size not in AscendAttentionBackend.get_supported_head_sizes()
        or spec.head_size_v != spec.head_size
        or spec.dtype not in (torch.float16, torch.bfloat16)
    ):
        raise NotImplementedError(
            "Ascend V2 requires LBNHC, 128/256-wide heads and 128-token pages"
        )
    page_bytes = 2 * spec.block_size * spec.num_kv_heads * spec.head_size * spec.dtype.itemsize
    if spec.page_size_bytes != page_bytes:
        raise NotImplementedError("Ascend V2 requires unpadded KV pages")
    return spec


def _validate_memory_plan(config: KVCacheConfig, page_bytes: int, extra_blocks: int) -> None:
    if config.num_blocks < 0 or extra_blocks < 0:
        raise ValueError("KV block counts must be nonnegative")
    if config.num_blocks == 0:
        # Graph profiling owns only private pages, with no native backing.
        if config.kv_cache_tensors or extra_blocks == 0:
            raise ValueError("KV profiling requires an empty tensor plan and private pages")
        return

    group = config.kv_cache_groups[0]
    # rc0 tensor sizes describe the shared backing across all layers.
    layer_bytes = config.num_blocks * page_bytes
    tensors = config.kv_cache_tensors
    if (
        len(tensors) != 1
        or tensors[0].host_resident
        or tensors[0].offset != 0
        or tensors[0].layers != group.layer_names
        or tensors[0].block_stride != page_bytes
        or tensors[0].layer_stride != layer_bytes
        or tensors[0].size != layer_bytes * len(group.layer_names)
    ):
        raise NotImplementedError("Ascend V2 requires the homogeneous native KV memory plan")


class PagedKVCache:
    """One homogeneous full-attention group with separately contiguous K/V."""

    def __init__(
        self, config: KVCacheConfig, device: torch.device, *, extra_blocks: int = 0
    ) -> None:
        spec = _validate_group_layout(config)
        _validate_memory_plan(config, spec.page_size_bytes, extra_blocks)
        group = config.kv_cache_groups[0]
        self.num_blocks = config.num_blocks
        self.block_size = spec.block_size
        self.device = device
        shape = (
            2,
            self.num_blocks + extra_blocks,
            spec.block_size,
            spec.num_kv_heads,
            spec.head_size,
        )
        # Same logical page budget and block IDs as the native planner, but
        # the public Ascend paged operators require contiguous K and V.
        self.caches = {
            name: torch.zeros(shape, dtype=spec.dtype, device=device) for name in group.layer_names
        }

    def apply_scheduler_updates(self, output: SchedulerOutput) -> None:
        """Zero newly allocated pages, then apply native partial-prefix CoW copies."""
        zero_ids = output.new_block_ids_to_zero
        copies = output.kv_cache_block_copies
        # Extra physical pages belong to the runner, never to the scheduler.
        # Validate the entire update before zeroing any destination.
        if zero_ids and any(not 0 <= block < self.num_blocks for block in zero_ids):
            raise ValueError("KV zero outside the logical block range")
        if copies and any(
            not 0 <= copy.src_block_id < self.num_blocks
            or not 0 <= copy.dst_block_id < self.num_blocks
            for copy in copies
        ):
            raise ValueError("KV copy outside the logical block range")
        if zero_ids:
            indices = torch.tensor(zero_ids, dtype=torch.long, device=self.device)
            for cache in self.caches.values():
                cache.index_fill_(1, indices, 0)
        if copies:
            src = torch.tensor(
                [copy.src_block_id for copy in copies], dtype=torch.long, device=self.device
            )
            dst = torch.tensor(
                [copy.dst_block_id for copy in copies], dtype=torch.long, device=self.device
            )
            for cache in self.caches.values():
                # Snapshot all sources before writes, including overlapping
                # copy endpoints. Cache ownership remains with the scheduler.
                cache.index_copy_(1, dst, cache.index_select(1, src))
