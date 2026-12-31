# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 model configs and native cache groups for Scheduler and Worker tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig


def qwen35_model_config(*, moe: bool = False) -> SimpleNamespace:
    """Text-only Qwen3.5-0.8B or Qwen3.5-35B-A3B with no weights or devices."""
    import torch

    num_layers = 40 if moe else 24
    text = SimpleNamespace(
        model_type="qwen3_5_moe_text" if moe else "qwen3_5_text",
        num_hidden_layers=num_layers,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (num_layers // 4),
        hidden_size=2048 if moe else 1024,
        num_attention_heads=16 if moe else 8,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32 if moe else 16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    if moe:
        text.num_experts = 256
        text.num_experts_per_tok = 8
        text.moe_intermediate_size = 512
        text.shared_expert_intermediate_size = 512
    else:
        text.intermediate_size = 3584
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
        dtype=torch.bfloat16,
    )


def qwen35_layer_configs(model: SimpleNamespace) -> dict[str, KVCacheLayerConfig]:
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateDtypeCalculator,
        MambaStateShapeCalculator,
    )
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

    text = model.hf_text_config
    full = AttentionSpec(
        block_size=16,
        num_kv_heads=text.num_key_value_heads,
        head_size=text.head_dim,
        dtype=model.dtype,
    )
    gdn = MambaSpec(
        block_size=256,
        shapes=MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_world_size=1,
            num_k_heads=text.linear_num_key_heads,
            num_v_heads=text.linear_num_value_heads,
            head_k_dim=text.linear_key_head_dim,
            head_v_dim=text.linear_value_head_dim,
            conv_kernel_size=text.linear_conv_kernel_dim,
        ),
        dtypes=MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            model.dtype, "auto", "float32"
        ),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )

    layers = {}
    for layer_idx, layer_type in enumerate(text.layer_types):
        prefix = f"model.layers.{layer_idx}"
        if layer_type == "full_attention":
            layers[f"{prefix}.self_attn.attn"] = FullAttentionManager.layer_config(full)
        else:
            layers[f"{prefix}.linear_attn"] = MambaManager.layer_config(gdn)
    return layers


def checkpointed_groups(groups: list[KVCacheGroup], alignment: int) -> list[KVCacheGroup]:
    """Give GDN groups the native layout for prefix caching."""
    from dataclasses import replace

    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    result = []
    for group in groups:
        if group.manager_cls is MambaManager:
            layers = {
                name: MambaManager.layer_config(
                    replace(spec, block_size=16),
                    enable_prefix_caching=True,
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=alignment,
                )
                for name, spec in group.kv_cache_specs.items()
            }
            group = KVCacheGroup.from_layers(layers)
        result.append(group)
    return result


def qwen35_groups(model_config: SimpleNamespace | None = None) -> list[KVCacheGroup]:
    """Use a deterministic three-group fixture to exercise order and capacity limits."""
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

    layers = qwen35_layer_configs(model_config or qwen35_model_config())
    groups: list[dict[str, KVCacheLayerConfig]] = [{}, {}, {}]
    for layer_idx, (name, layer) in reversed(list(enumerate(layers.items()))):
        if isinstance(layer.spec, AttentionSpec):
            groups[1][name] = layer
        else:
            groups[0 if layer_idx < len(layers) // 2 else 2][name] = layer
    return [KVCacheGroup.from_layers(group) for group in groups]
