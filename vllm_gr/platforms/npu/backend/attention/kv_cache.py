# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""NPU physical KV storage; native vLLM owns all logical block allocation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig


class PagedKVCache:
    """One homogeneous full-attention group with separately contiguous K/V."""

    def __init__(
        self, config: KVCacheConfig, device: torch.device, *, extra_blocks: int = 0
    ) -> None:
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        if len(config.kv_cache_groups) != 1:
            raise NotImplementedError("Ascend V2 requires one homogeneous KV cache group")
        group = config.kv_cache_groups[0]
        spec = group.kv_cache_spec
        if not isinstance(spec, FullAttentionSpec):
            raise NotImplementedError("Ascend V2 supports full decoder attention only")
        if spec.head_size_v != spec.head_size or spec.block_size != 128:
            raise NotImplementedError("Ascend V2 requires equal K/V heads and 128-token pages")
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
        planned_bytes = sum(tensor.size for tensor in config.kv_cache_tensors)
        expected_bytes = config.num_blocks * spec.page_size_bytes * len(group.layer_names)
        if planned_bytes != expected_bytes:
            raise NotImplementedError("Ascend V2 requires the homogeneous native KV memory plan")
        self.caches = {
            name: torch.zeros(shape, dtype=spec.dtype, device=device) for name in group.layer_names
        }

    def apply_scheduler_updates(self, output: SchedulerOutput) -> None:
        """Zero newly allocated pages, then apply native partial-prefix CoW copies."""
        zero_ids = output.new_block_ids_to_zero
        copies = output.kv_cache_block_copies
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
