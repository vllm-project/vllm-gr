# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 model configs and native cache groups for Scheduler and Worker tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheGroup


def qwen35_model_config(*, moe: bool = False) -> SimpleNamespace:
    """Text-only Qwen3.5-0.8B or Qwen3.5-35B-A3B with no weights or devices."""
    num_layers = 40 if moe else 24
    text = SimpleNamespace(
        model_type="qwen3_5_moe_text" if moe else "qwen3_5_text",
        num_hidden_layers=num_layers,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (num_layers // 4),
        hidden_size=2048 if moe else 1024,
        intermediate_size=None if moe else 3584,
        num_attention_heads=16 if moe else 8,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32 if moe else 16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    return SimpleNamespace(
        architecture=(
            "Qwen3_5MoeForConditionalGeneration" if moe else "Qwen3_5ForConditionalGeneration"
        ),
        hf_text_config=text,
        is_hybrid=True,
        is_moe=moe,
        is_multimodal_model=True,
        multimodal_config=SimpleNamespace(language_model_only=True),
        enforce_eager=True,
        dtype="torch.bfloat16",
    )


def qwen35_groups(model_config: SimpleNamespace | None = None) -> list[KVCacheGroup]:
    import torch
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec

    text = (model_config or qwen35_model_config()).hf_text_config
    full = AttentionSpec(
        block_size=16,
        num_kv_heads=text.num_key_value_heads,
        head_size=text.head_dim,
        dtype=torch.bfloat16,
    )
    k_dim, v_dim = text.linear_key_head_dim, text.linear_value_head_dim
    v_heads = text.linear_num_value_heads
    channels = 2 * text.linear_num_key_heads * k_dim + v_heads * v_dim
    gdn = MambaSpec(
        block_size=256,
        shapes=((channels, text.linear_conv_kernel_dim - 1), (v_heads, v_dim, k_dim)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )

    def gdn_group(start: int, end: int) -> KVCacheGroup:
        return KVCacheGroup(
            kv_cache_specs={
                f"model.layers.{i}.linear_attn": gdn
                for i in reversed(range(start, end))
                if text.layer_types[i] == "linear_attention"
            },
            manager_config=MambaManager.config(),
            block_size=gdn.block_size,
        )

    full_group = KVCacheGroup(
        kv_cache_specs={
            f"model.layers.{i}.self_attn.attn": full
            for i in reversed(range(text.num_hidden_layers))
            if text.layer_types[i] == "full_attention"
        },
        manager_config=FullAttentionManager.config(),
        block_size=full.block_size,
        dcp_sharded=True,
    )
    mid = text.num_hidden_layers // 2
    return [gdn_group(0, mid), full_group, gdn_group(mid, text.num_hidden_layers)]
