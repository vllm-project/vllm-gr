# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-side static dispatch for the single-launch CUDA Beam decode kernels."""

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

    def query_tiles(self, width: int, group: int) -> int:
        """CTAs per request and KV head, including the last partial query tile."""
        return (width * group + self.block_m - 1) // self.block_m

    @property
    def graph_key(self) -> tuple[int, ...]:
        return (self.fa_version, self.block_m, self.block_n, self.num_warps, self.num_stages)


_SUPPORTED_FA: dict[tuple[int, ...], tuple[int, ...]] = {
    (8, 0): (2,),
    (9, 0): (2, 3),
    (12, 0): (2,),
}

# The launcher passes M/N as constexpr arguments and warps/stages as compiler options.
FUSED_CONFIG = BeamDecodeConfig(block_m=32, block_n=128, num_warps=4, num_stages=2)
_SMALL_GRID = BeamDecodeConfig(block_m=16, block_n=128, num_warps=4, num_stages=2)
_SHORT_PREFIX = BeamDecodeConfig(block_m=16, block_n=64, num_warps=4, num_stages=1)
_EIGHT_WARPS = BeamDecodeConfig(block_m=32, block_n=128, num_warps=8, num_stages=2)
_HOPPER_FA3 = BeamDecodeConfig(block_m=64, block_n=128, num_warps=4, num_stages=2, fa_version=3)


def _tile_size_sm80(shape: PrefixShape, suffix_length: int, sm_count: int) -> BeamDecodeConfig:
    """Choose among the SM80 specializations for a uniform, known prefix."""
    group = shape.heads // shape.kv_heads
    # The short-prefix variants target BF16, a full pair of private tokens,
    # whole GQA groups per query tile and whole pages per KV tile.
    if (
        shape.dtype != "torch.bfloat16"
        or shape.dim != 128
        or suffix_length != 2
        or group == 1
        or _SMALL_GRID.block_m % group
        or _SHORT_PREFIX.block_n % shape.block_size
        or shape.length < shape.block_size
        or sm_count <= 0
    ):
        return FUSED_CONFIG

    # Estimate parallelism with the general tile, before choosing a smaller M.
    # Compare CTA counts to SM count, not to a particular batch or beam width.
    if shape.length > 2 * FUSED_CONFIG.block_n:
        return FUSED_CONFIG
    ctas = shape.batch * shape.kv_heads * FUSED_CONFIG.query_tiles(shape.width, group)
    if ctas < sm_count:
        return _SMALL_GRID
    if shape.length <= FUSED_CONFIG.block_n:
        return _SHORT_PREFIX if ctas < 2 * sm_count else _EIGHT_WARPS
    return FUSED_CONFIG


def _tile_size_sm90(shape: PrefixShape) -> BeamDecodeConfig | None:
    """The Hopper WGMMA layout requires a fixed 64 x 128 tile."""
    if (
        shape.dtype == "torch.bfloat16"
        and shape.dim == 128
        and shape.block_size == 16
        and shape.heads == 2 * shape.kv_heads
    ):
        return _HOPPER_FA3
    return None


def resolve_fused_config(
    shape: PrefixShape,
    *,
    prefix_lengths: Sequence[int],
    suffix_length: int,
    fa_version: int,
    capability: tuple[int, ...],
    sm_count: int,
) -> BeamDecodeConfig | None:
    """Select a launch from host metadata. None keeps the native attention path."""
    if (
        fa_version not in _SUPPORTED_FA.get(capability, ())
        or shape.dtype not in ("torch.float16", "torch.bfloat16")
        or shape.dim not in (64, 128)
        or min(shape.batch, shape.width, shape.heads, shape.kv_heads, shape.block_size) <= 0
        or shape.heads % shape.kv_heads
    ):
        return None
    if fa_version == 3:
        return _tile_size_sm90(shape)

    # Other FA2 devices use the general tile. Generic graph capture has no
    # length-specific key, so it supplies no host lengths even for a uniform batch.
    if (
        capability != (8, 0)
        or len(prefix_lengths) != shape.batch
        or any(n != shape.length for n in prefix_lengths)
    ):
        return FUSED_CONFIG
    return _tile_size_sm80(shape, suffix_length, sm_count)
