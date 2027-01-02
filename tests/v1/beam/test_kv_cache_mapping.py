# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from dataclasses import replace
from types import SimpleNamespace

import pytest
from vllm.model_executor.layers.mamba import mamba_utils
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

from tests.helpers.qwen35_kv import qwen35_groups, qwen35_model_config
from vllm_gr.models import get_beam_model_spec
from vllm_gr.models.beam_model_spec import FullAttentionLayerSpec, GDNLayerSpec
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
    assert spec.is_moe is moe
    assert spec.layers[0] == GDNLayerSpec(0, 16, num_v_heads, 128, 128, 4)
    assert spec.layers[3] == FullAttentionLayerSpec(3, num_heads, 2, 256)
    groups = qwen35_groups(model)
    conv_shape = (channels, 3) if mamba_utils.is_conv_state_dim_first() else (3, channels)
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
            assert mapping.get_layer(layer.layer_idx) is layer
            group = ordered[layer.kv_cache_group_id]
            native = group.kv_cache_specs[layer.layer_name]
            if layer.layer_idx % 4 != 3:
                assert native.shapes == (conv_shape, (num_v_heads, 128, 128))


def test_nonperiodic_layers_and_per_layer_head_overrides() -> None:
    model = qwen35_model_config()
    arch = SimpleNamespace(total_num_attention_heads=8, total_num_kv_heads=2, head_size=256)
    model.model_arch_config = [arch] * 24
    model.model_arch_config[3] = SimpleNamespace(
        total_num_attention_heads=16, total_num_kv_heads=2, head_size=256
    )
    spec = get_beam_model_spec(model)
    assert spec.layers[3] == FullAttentionLayerSpec(3, 16, 2, 256)

    types = model.hf_text_config.layer_types
    types[0], types[3] = types[3], types[0]
    spec = get_beam_model_spec(model)
    mapping = get_beam_kv_cache_mapping(spec, _cache_config(qwen35_groups(model)))
    assert mapping.full_attention_layer_names[0] == "model.layers.0.self_attn.attn"
    with pytest.raises(ValueError, match="Unexpected KV cache spec"):
        get_beam_kv_cache_mapping(spec, _cache_config(qwen35_groups()))


@pytest.mark.parametrize(  # type: ignore[misc]
    "layer_name", ["model.layers.self_attn", "layers.-1.attn", "layers.24.attn", "layers.0.2.attn"]
)
def test_invalid_decoder_layer_indices(layer_name: str) -> None:
    spec = get_beam_model_spec(qwen35_model_config())
    with pytest.raises(ValueError, match="Unknown Beam decoder layer"):
        spec.get_layer(layer_name)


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


@pytest.mark.parametrize(  # type: ignore[misc]
    ("layout", "conv_shape"), [("SD", (3, 4096)), ("DS", (4096, 3))]
)
def test_conv_axis_order_and_distinct_gdn_head_dimensions(
    monkeypatch: pytest.MonkeyPatch, layout: str, conv_shape: tuple[int, int]
) -> None:
    monkeypatch.setattr(mamba_utils, "get_conv_state_layout", lambda: layout)
    model = qwen35_model_config()
    model.hf_text_config.linear_key_head_dim = 64
    spec = get_beam_model_spec(model)
    groups = qwen35_groups(model)
    config = _cache_config(groups)
    states = groups[0].kv_cache_specs
    name = next(iter(states))
    assert states[name].shapes == (conv_shape, (16, 128, 64))
    get_beam_kv_cache_mapping(spec, config)
    for shapes in (
        (conv_shape, (16, 64, 128)),
        (conv_shape[::-1], (16, 128, 64)),
        ((conv_shape[0], conv_shape[1] + 1), (16, 128, 64)),
        (conv_shape, (32, 128, 64)),
    ):
        states[name] = replace(states[name], shapes=shapes)
        with pytest.raises(ValueError, match="Unexpected KV cache spec"):
            get_beam_kv_cache_mapping(spec, config)


def test_session_owned_gdn_maps_only_full_attention_pages() -> None:
    spec = get_beam_model_spec(qwen35_model_config())
    groups = qwen35_groups()
    full = groups[1]
    cache = _cache_config([full])
    mapping = get_beam_kv_cache_mapping(spec, cache, gdn_state_owner="session")
    indices = tuple(range(3, 24, 4))
    assert mapping.groups[0].layer_indices == indices
    assert tuple(layer.layer_idx for layer in mapping.layers) == indices
    assert mapping.get_layer(3) is mapping.layers[0]
    assert mapping.get_layer(0) is None
    assert mapping.full_attention_layer_names == tuple(
        f"model.layers.{i}.self_attn.attn" for i in indices
    )
    reordered = replace(full, kv_cache_specs=dict(reversed(full.kv_cache_specs.items())))
    assert (
        get_beam_kv_cache_mapping(spec, _cache_config([reordered]), gdn_state_owner="session")
        == mapping
    )
    with pytest.raises(ValueError, match="Incomplete"):
        get_beam_kv_cache_mapping(spec, cache)
    with pytest.raises(ValueError, match="Unexpected Beam KV cache layer"):
        get_beam_kv_cache_mapping(spec, _cache_config(groups), gdn_state_owner="session")
    reordered.kv_cache_specs.pop(mapping.full_attention_layer_names[0])
    with pytest.raises(ValueError, match="Incomplete"):
        get_beam_kv_cache_mapping(spec, _cache_config([reordered]), gdn_state_owner="session")
