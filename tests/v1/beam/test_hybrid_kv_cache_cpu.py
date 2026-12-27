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
from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
    _validate_gdn_ssm_layout,
)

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
            _validate_gdn_ssm_layout(ssm_state, "triton", layer.layer_name)
        else:
            assert layer.layer_name in mapping.full_attention_layer_names
            assert view.shape == (
                native.num_blocks,
                spec.num_kv_heads,
                mapping.full_attention_block_size,
                spec.head_size + spec.head_size_v,
            )


def test_gdn_unaligned_ssm_after_conv_state() -> None:
    model = qwen35_model_config()
    text = model.hf_text_config
    text.linear_num_key_heads = text.linear_num_value_heads = 1
    text.linear_key_head_dim = 64
    text.linear_value_head_dim = 100
    name = "model.layers.0.linear_attn"
    spec = qwen35_layer_configs(model)[name].spec
    assert isinstance(spec, MambaSpec)
    # The 1,368-byte BF16 conv state offsets the FP32 SSM within each aligned page.
    pages = torch.empty((2, 1, 1, spec.page_size_bytes + 8), dtype=torch.uint8)
    _, state = spec.split_states(pages[..., : spec.page_size_bytes])
    assert state.storage_offset() * state.element_size() == 1368
    assert state.stride(0) * state.element_size() % 16 == 0
    with pytest.raises(ValueError, match="16-byte alignment"):
        _validate_gdn_ssm_layout(state, "triton", name)


def test_gdn_ssm_slot_layout_allows_aligned_padding() -> None:
    rows = torch.empty((2, 3, 4, 4), dtype=torch.float32)
    state = rows[:, :2]
    assert state[0].is_contiguous() and not state.is_contiguous()
    _validate_gdn_ssm_layout(state, "triton", "gdn")
    with pytest.raises(ValueError, match="slot layout"):
        _validate_gdn_ssm_layout(state.transpose(1, 2), "triton", "gdn")
    with pytest.raises(ValueError, match="slot layout"):
        _validate_gdn_ssm_layout(state[:1].expand_as(state), "triton", "gdn")
    odd_stride = torch.empty((2, 33), dtype=torch.float32)[:, :32].view_as(state)
    with pytest.raises(ValueError, match="16-byte alignment"):
        _validate_gdn_ssm_layout(odd_stride, "triton", "gdn")
    _validate_gdn_ssm_layout(odd_stride, "flashinfer", "gdn")
