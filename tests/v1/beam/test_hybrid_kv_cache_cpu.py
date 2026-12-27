# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise the native vLLM cache planner and per-layer views without model weights."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import KVCacheLayout, MambaSpec
from vllm.v1.worker.utils import allocate_kv_cache

from tests.helpers.qwen35_kv import qwen35_layer_configs, qwen35_model_config
from vllm_gr.models import get_beam_model_spec
from vllm_gr.v1.beam.kv_cache_mapping import get_beam_kv_cache_mapping

pytestmark = [pytest.mark.l2, pytest.mark.cpu_test]


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])  # type: ignore[misc]
def test_hybrid_mapping_matches_native_cache_views(moe: bool) -> None:
    model = qwen35_model_config(moe=moe)
    layers = qwen35_layer_configs(model)
    layout = KVCacheLayout.BLNHC
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: layout, prefix_cache_retention_interval=None
        ),
    )
    groups = get_kv_cache_groups(config, layers)
    native = get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    mapping = get_beam_kv_cache_mapping(get_beam_model_spec(model), native)
    views = allocate_kv_cache(native, torch.device("cpu"), layout)
    assert len(mapping.layers) == len(views) == model.hf_text_config.num_hidden_layers
    for layer in mapping.layers:
        spec = groups[layer.kv_cache_group_id].kv_cache_specs[layer.layer_name]
        view = views[layer.layer_name]
        if isinstance(spec, MambaSpec):
            assert layer.layer_name not in mapping.full_attention_layer_names
            conv_state, ssm_state = spec.split_states(view)
            assert conv_state.shape == (native.num_blocks, *spec.shapes[0])
            assert ssm_state.shape == (native.num_blocks, *spec.shapes[1])
            assert (conv_state.dtype, ssm_state.dtype) == (torch.bfloat16, torch.float32)
        else:
            assert layer.layer_name in mapping.full_attention_layer_names
            assert view.shape == (
                native.num_blocks,
                spec.num_kv_heads,
                mapping.full_attention_block_size,
                spec.head_size + spec.head_size_v,
            )
