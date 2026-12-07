# mypy: disable-error-code="no-untyped-def,no-untyped-call"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from dataclasses import replace

import pytest

from vllm_gr.v1.attention.backends.beam_prefix_policy import PrefixShape
from vllm_gr.v1.attention.backends.cuda import beam_decode_tiles
from vllm_gr.v1.attention.backends.cuda.beam_decode_tiles import FUSED_CONFIG

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize(
    "changes,suffix,capability,expected",
    [
        ({"batch": 1, "length": 16}, 2, (8, 0), (16, 128, 4, 2)),
        ({"batch": 1, "length": 256}, 2, (8, 0), (16, 128, 4, 2)),
        ({}, 2, (8, 0), (16, 64, 4, 1)),
        ({"batch": 1, "width": 256}, 2, (8, 0), (16, 64, 4, 1)),
        ({"batch": 4}, 2, (8, 0), (32, 128, 8, 2)),
        ({"batch": 2, "width": 256}, 2, (8, 0), (32, 128, 8, 2)),
        ({"batch": 1, "length": 15}, 2, (8, 0), FUSED_CONFIG.graph_key),
        ({"batch": 1, "length": 257}, 2, (8, 0), FUSED_CONFIG.graph_key),
        ({"length": 129}, 2, (8, 0), FUSED_CONFIG.graph_key),
        ({"width": 64}, 2, (8, 0), FUSED_CONFIG.graph_key),
        ({"heads": 8}, 2, (8, 0), FUSED_CONFIG.graph_key),
        ({"dtype": "torch.float16"}, 2, (8, 0), FUSED_CONFIG.graph_key),
        ({}, 1, (8, 0), FUSED_CONFIG.graph_key),
        ({}, 2, (9, 0), FUSED_CONFIG.graph_key),
        ({}, 2, (), FUSED_CONFIG.graph_key),
    ],
)
def test_static_fused_tile_for_onerec_and_unmeasured_shapes(changes, suffix, capability, expected):
    shape = PrefixShape(2, 128, 128, 16, 8, 128, "torch.bfloat16", 16)
    tile = beam_decode_tiles.static_fused_config(replace(shape, **changes), suffix, capability)
    assert tile.graph_key == expected


@pytest.mark.parametrize(
    "capability,version,supported",
    [
        ((8, 0), 2, True),
        ((8, 0), 3, False),
        ((9, 0), 2, True),
        ((9, 0), 3, True),
        ((9, 0), 4, False),
        ((7, 0), 2, False),
    ],
)
def test_fused_config_uses_resolved_flash_attention_version(capability, version, supported):
    shape = PrefixShape(2, 128, 128, 16, 8, 128, "torch.bfloat16", 16)
    config = beam_decode_tiles.resolve_fused_config(
        shape,
        prefix_lengths=[128, 128],
        suffix_length=2,
        fa_version=version,
        capability=capability,
    )
    assert (config is not None) == supported
