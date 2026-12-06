# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from dataclasses import replace

import pytest

from vllm_gr.v1.attention.backends.beam_prefix_policy import PrefixShape
from vllm_gr.v1.attention.backends.cuda.beam_decode_calibrate import _anchor_configs
from vllm_gr.v1.attention.backends.cuda.beam_decode_profiles import (
    BeamDecodeCalibration,
    DecodeTimes,
)
from vllm_gr.v1.attention.backends.cuda.beam_decode_tiles import static_fused_config

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]
_BASE = (128, 256, 512, 1024, 2048, 4096)


@pytest.mark.parametrize(
    "width,suffix,capability,limit,extra",
    [
        (128, 2, (8, 0), 8190, (16, 32, 64, 257)),
        (256, 2, (8, 0), 8190, (16, 32, 64, 129)),
        (128, 1, (8, 0), 8190, ()),
        (128, 2, (9, 0), 8190, ()),
        (256, 2, (8, 0), 130, (16, 32, 64, 129)),
        (128, 2, (8, 0), 31, (16,)),
        (256, 2, (8, 0), 15, ()),
        (128, 2, (8, 0), 0, ()),
    ],
)
def test_anchors_follow_selected_tile_and_fit_capacity(width, suffix, capability, limit, extra):
    shape = PrefixShape(1, width, 1, 16, 8, 128, "torch.bfloat16", 16)
    anchors = _anchor_configs(shape, suffix, capability, limit)
    expected = sorted({min(n, limit) for n in _BASE} | set(extra)) if limit > 0 else []
    assert list(anchors) == expected
    for length, tile in anchors.items():
        assert tile == static_fused_config(replace(shape, length=length), suffix, capability)


@pytest.mark.parametrize("width,length", [(128, 17), (128, 96), (256, 130), (128, 258)])
def test_short_and_post_transition_lengths_can_use_their_own_calibration(width, length):
    shape = PrefixShape(1, width, length, 16, 8, 128, "torch.bfloat16", 16)
    anchors = _anchor_configs(shape, 2, (8, 0), 4096)
    profile = BeamDecodeCalibration(
        {"capability": [8, 0]},
        2,
        (shape.dtype, shape.heads, shape.kv_heads, shape.dim, shape.block_size),
        {(1, width, 2): {n: DecodeTimes(100, 80, tile) for n, tile in anchors.items()}},
    )
    winner = static_fused_config(shape, 2, (8, 0))
    assert profile.best(1, width, length, 2, winner) == winner
