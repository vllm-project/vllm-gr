# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from dataclasses import replace
from types import SimpleNamespace

import pytest
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

from tests.helpers.qwen35_kv import qwen35_groups, qwen35_model_config
from vllm_gr.models import get_beam_model_spec
from vllm_gr.models.beam_model_spec import FullAttentionLayerSpec, GDNLayerSpec
from vllm_gr.models.qwen3_5 import QWEN3_5_0_8B
from vllm_gr.v1.beam.kv_cache_mapping import get_beam_kv_cache_mapping

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _cache_config(groups: list[KVCacheGroup]) -> KVCacheConfig:
    return KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("moe", "num_layers", "num_heads", "num_v_heads", "channels"),
    [(False, 24, 8, 16, 6144), (True, 40, 16, 32, 8192)],
)
def test_mapping_follows_decoder_depth_across_native_group_orders(
    moe: bool, num_layers: int, num_heads: int, num_v_heads: int, channels: int
) -> None:
    model = qwen35_model_config(moe=moe)
    spec = get_beam_model_spec(model)
    assert spec.variant == (None if moe else QWEN3_5_0_8B)
    assert spec.is_moe is moe
    assert spec.layers[0] == GDNLayerSpec(0, 16, num_v_heads, 128, 128, 4)
    assert spec.layers[3] == FullAttentionLayerSpec(3, num_heads, 2, 256)
    groups = qwen35_groups(model)
    full = groups.pop(1)
    for index in range(3):
        ordered = [*groups[:index], full, *groups[index:]]
        mapping = get_beam_kv_cache_mapping(spec, _cache_config(ordered))
        assert mapping.full_attention_group_id == index
        assert mapping.full_attention_block_size == 16
        assert mapping.full_attention_layer_names == tuple(
            f"model.layers.{i}.self_attn.attn" for i in range(3, num_layers, 4)
        )
        assert [layer.layer_idx for layer in mapping.layers] == list(range(num_layers))
        for layer in mapping.layers:
            group = ordered[layer.kv_cache_group_id]
            native = group.kv_cache_specs[layer.layer_name]
            if layer.layer_idx % 4 != 3:
                assert native.shapes == ((channels, 3), (num_v_heads, 128, 128))


def test_nonperiodic_layers_and_per_layer_head_overrides() -> None:
    model = qwen35_model_config()
    arch = SimpleNamespace(total_num_attention_heads=8, total_num_kv_heads=2, head_size=256)
    model.model_arch_config = [arch] * 24
    model.model_arch_config[3] = SimpleNamespace(
        total_num_attention_heads=16, total_num_kv_heads=2, head_size=256
    )
    spec = get_beam_model_spec(model)
    assert spec.layers[3] == FullAttentionLayerSpec(3, 16, 2, 256)
    assert spec.variant is None

    types = model.hf_text_config.layer_types
    types[0], types[3] = types[3], types[0]
    spec = get_beam_model_spec(model)
    assert spec.variant is None
    mapping = get_beam_kv_cache_mapping(spec, _cache_config(qwen35_groups(model)))
    assert mapping.full_attention_layer_names[0] == "model.layers.0.self_attn.attn"
    with pytest.raises(ValueError, match="Unexpected KV cache spec"):
        get_beam_kv_cache_mapping(spec, _cache_config(qwen35_groups()))


def test_unknown_architecture_or_layer_type_rejected_before_mapping() -> None:
    model = qwen35_model_config()
    model.architecture = "OtherForConditionalGeneration"
    with pytest.raises(ValueError, match="Unsupported hybrid Beam architecture"):
        get_beam_model_spec(model)

    model = qwen35_model_config()
    model.hf_text_config.layer_types[0] = "sliding_attention"
    with pytest.raises(ValueError, match="layer_types"):
        get_beam_model_spec(model)


def test_invalid_groups_and_missing_or_duplicate_layers() -> None:
    spec = get_beam_model_spec(qwen35_model_config())
    gdn, full, tail = qwen35_groups()
    for groups, message in (
        ([gdn, tail], "Incomplete"),
        ([gdn, full], "Incomplete"),
        ([full, full, gdn, tail], "only one full-attention"),
        ([gdn, full, gdn], "Duplicate"),
        ([gdn, replace(full, block_size=32), tail], "block size"),
        ([gdn, replace(full, host_resident=True), tail], "device"),
        ([gdn, replace(full, kv_cache_specs={}), tail], "nonempty"),
    ):
        with pytest.raises(ValueError, match=message):
            get_beam_kv_cache_mapping(spec, _cache_config(groups))


def test_invalid_cache_type_and_head_dimensions() -> None:
    spec = get_beam_model_spec(qwen35_model_config())
    gdn, full, tail = qwen35_groups()
    for group, change in (
        (gdn, {"mamba_type": MambaAttentionBackendEnum.MAMBA2}),
        (full, {"num_kv_heads": 4}),
        (full, {"head_size": 128}),
    ):
        name = next(iter(group.kv_cache_specs))
        native = group.kv_cache_specs[name]
        group.kv_cache_specs[name] = replace(native, **change)
        with pytest.raises(ValueError, match="Unexpected KV cache spec"):
            get_beam_kv_cache_mapping(spec, _cache_config([gdn, full, tail]))
        group.kv_cache_specs[name] = native


def test_conv_axis_order_and_distinct_gdn_head_dimensions() -> None:
    model = qwen35_model_config()
    model.hf_text_config.linear_key_head_dim = 64
    spec = get_beam_model_spec(model)
    groups = qwen35_groups(model)
    config = _cache_config(groups)
    states = groups[0].kv_cache_specs
    name = next(iter(states))
    states[name] = replace(states[name], shapes=((3, 4096), (16, 128, 64)))
    get_beam_kv_cache_mapping(spec, config)
    for shapes in (((3, 4096), (16, 64, 128)), ((3, 6144), (16, 128, 64))):
        states[name] = replace(states[name], shapes=shapes)
        with pytest.raises(ValueError, match="Unexpected KV cache spec"):
            get_beam_kv_cache_mapping(spec, config)
