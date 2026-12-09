# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Static tile selection for the single-launch Beam decode kernels."""

from collections.abc import Sequence
from dataclasses import dataclass

from vllm_gr.v1.attention.backends.beam_prefix_policy import PrefixShape


@dataclass(frozen=True, slots=True)
class BeamDecodeConfig:
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int
    fa_version: int = 2

    @property
    def graph_key(self) -> tuple[int, ...]:
        return (self.fa_version, self.block_m, self.block_n, self.num_warps, self.num_stages)


FUSED_CONFIG = BeamDecodeConfig(block_m=32, block_n=128, num_warps=4, num_stages=2)
_HOPPER_FA3 = BeamDecodeConfig(block_m=64, block_n=128, num_warps=4, num_stages=2, fa_version=3)
_SUPPORTED_FA = {(8, 0): (2,), (9, 0): (2, 3), (12, 0): (2,)}


_SMALL_GRID = BeamDecodeConfig(block_m=16, block_n=128, num_warps=4, num_stages=2)
_SHORT_PREFIX = BeamDecodeConfig(block_m=16, block_n=64, num_warps=4, num_stages=1)
_EIGHT_WARPS = BeamDecodeConfig(block_m=32, block_n=128, num_warps=8, num_stages=2)


def static_fused_config(
    shape: PrefixShape, suffix_length: int, capability: tuple[int, ...]
) -> BeamDecodeConfig:
    """Select an offline-measured tile for the requested fused implementation."""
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


def resolve_fused_config(
    shape: PrefixShape,
    *,
    prefix_lengths: Sequence[int],
    suffix_length: int,
    fa_version: int,
    capability: tuple[int, ...],
) -> BeamDecodeConfig | None:
    """Return a supported tile without probing or timing either implementation."""
    if (
        fa_version not in _SUPPORTED_FA.get(capability, ())
        or shape.dtype not in ("torch.float16", "torch.bfloat16")
        or shape.dim not in (64, 128)
        or min(shape.batch, shape.width, shape.heads, shape.kv_heads, shape.block_size) <= 0
        or shape.heads % shape.kv_heads
    ):
        return None
    if fa_version == 3:
        if (
            shape.dtype == "torch.bfloat16"
            and shape.dim == 128
            and shape.block_size == 16
            and shape.heads == 2 * shape.kv_heads
        ):
            return _HOPPER_FA3
        return None
    # Ragged batches and captures with dynamic lengths use the general FA2 tile.
    if len(prefix_lengths) != shape.batch or any(n != shape.length for n in prefix_lengths):
        return FUSED_CONFIG
    return static_fused_config(shape, suffix_length, capability)
