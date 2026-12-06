# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Static tile selection for the single-launch GQA Beam decode kernel."""

from vllm_gr.v1.attention.backends.beam_prefix_policy import PrefixShape
from vllm_gr.v1.attention.backends.cuda.beam_decode_profiles import FUSED_CONFIG, BeamDecodeConfig


_SMALL_GRID = BeamDecodeConfig(block_m=16, block_n=128, num_warps=4, num_stages=2)
_SHORT_PREFIX = BeamDecodeConfig(block_m=16, block_n=64, num_warps=4, num_stages=1)
_EIGHT_WARPS = BeamDecodeConfig(block_m=32, block_n=128, num_warps=8, num_stages=2)


def static_fused_config(
    shape: PrefixShape, suffix_length: int, capability: tuple[int, ...]
) -> BeamDecodeConfig:
    """Select an offline-measured tile. The online probe decides whether to use it."""
    # Measurements cover SM80 OneRec BF16, two Q heads per KV head, and the second
    # suffix step. Keep the general tile outside the measured geometry and lengths.
    if (
        capability != (8, 0)
        or shape.dtype != "torch.bfloat16"
        or (shape.heads, shape.kv_heads, shape.dim, shape.block_size) != (16, 8, 128, 16)
        or shape.batch not in (1, 2, 4)
        or shape.width not in (128, 256)
        or suffix_length != 2
        or not 16 <= shape.length <= 256
    ):
        return FUSED_CONFIG

    beams = shape.batch * shape.width
    if beams == 128:
        return _SMALL_GRID
    if shape.length <= 128:
        return _SHORT_PREFIX if beams == 256 else _EIGHT_WARPS
    return FUSED_CONFIG
