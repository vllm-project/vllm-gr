# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from dataclasses import replace

import pytest
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from tests.helpers.qwen35_kv import qwen35_groups
from vllm_gr.v1.beam.kv_layout import resolve_qwen35_layout

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_qwen35_layout_follows_layer_numbers_and_native_group_order() -> None:
    groups = qwen35_groups()
    dense = groups.pop(1)
    for index in range(3):
        layout = resolve_qwen35_layout([*groups[:index], dense, *groups[index:]])
        assert layout.dense_index == index
        assert layout.block_size == 16
        assert layout.dense_layers == tuple(
            f"model.layers.{i}.self_attn.attn" for i in range(3, 24, 4)
        )
        assert layout.gdn_layers == tuple(
            f"model.layers.{i}.linear_attn" for i in range(24) if i % 4 != 3
        )


def test_qwen35_layout_rejects_invalid_groups_and_layers() -> None:
    gdn, dense, tail = qwen35_groups()
    for groups in ([gdn, tail], [gdn, dense], [dense, dense, gdn, tail], [gdn, dense, gdn]):
        with pytest.raises(ValueError, match="Qwen3.5"):
            resolve_qwen35_layout(groups)
    with pytest.raises(ValueError, match="block size"):
        resolve_qwen35_layout([gdn, replace(dense, block_size=32), tail])
    key = next(iter(gdn.kv_cache_specs))
    gdn.kv_cache_specs[key] = replace(
        gdn.kv_cache_specs[key], mamba_type=MambaAttentionBackendEnum.MAMBA2
    )
    with pytest.raises(ValueError, match="Unexpected"):
        resolve_qwen35_layout([gdn, dense, tail])
