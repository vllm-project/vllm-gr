# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native Qwen3.5 cache groups for scheduler and worker tests."""

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec


def qwen35_groups() -> list[KVCacheGroup]:
    dense = AttentionSpec(block_size=16, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
    gdn = MambaSpec(
        block_size=256,
        shapes=((6144, 3), (16, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )

    def gdn_group(start: int) -> KVCacheGroup:
        return KVCacheGroup(
            kv_cache_specs={
                f"model.layers.{i}.linear_attn": gdn
                for i in range(start + 11, start - 1, -1)
                if i % 4 != 3
            },
            manager_config=MambaManager.config(),
            block_size=gdn.block_size,
        )

    dense_group = KVCacheGroup(
        kv_cache_specs={f"model.layers.{i}.self_attn.attn": dense for i in range(23, 0, -4)},
        manager_config=FullAttentionManager.config(),
        block_size=dense.block_size,
        dcp_sharded=True,
    )
    return [gdn_group(0), dense_group, gdn_group(12)]
