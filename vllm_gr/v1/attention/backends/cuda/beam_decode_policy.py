# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve a single-launch Beam decode configuration from host metadata."""

from collections.abc import Sequence
from typing import Any

from vllm_gr.v1.attention.backends.beam_prefix_policy import PrefixShape
from vllm_gr.v1.attention.backends.cuda import beam_decode_tiles
from vllm_gr.v1.attention.backends.cuda.beam_decode_profiles import (
    FUSED_CONFIG,
    BeamDecodeCalibration,
    BeamDecodeConfig,
    DecodeContext,
)

__all__ = ["BeamDecodeConfig", "FUSED_CONFIG", "resolve_beam_decode_plan"]

_SUPPORTED_FA = {(8, 0): (2,), (9, 0): (2, 3), (12, 0): (2,)}


def resolve_beam_decode_plan(
    shape: PrefixShape,
    *,
    prefix_lengths: Sequence[int],
    suffix_length: int,
    fa_version: int,
    fingerprint: dict[str, Any],
    mode: str = "auto",
    calibration: BeamDecodeCalibration | None = None,
    context: DecodeContext | None = None,
) -> BeamDecodeConfig | None:
    """Select a measured production plan or the explicit benchmark configuration.

    An auto miss leaves the existing Beam attention dispatcher in control.
    Forced evaluation bypasses timing profiles, but must satisfy the same
    device, dtype and geometry requirements. The caller checks tensor layout
    and attention features before launching the chosen configuration.
    """
    if mode not in ("auto", "force_fused"):
        raise ValueError(f"Unknown fused Beam decode mode: {mode!r}")
    capability = tuple(fingerprint.get("capability", ()))
    if not (
        fa_version in _SUPPORTED_FA.get(capability, ())
        and shape.dtype in ("torch.float16", "torch.bfloat16")
        and shape.dim in (64, 128)
        and shape.block_size > 0
        and shape.batch > 0
        and shape.width > 0
        and shape.heads > 0
        and shape.kv_heads > 0
        and shape.heads % shape.kv_heads == 0
    ):
        if mode != "auto":
            raise ValueError(
                f"Cannot {mode} for {shape} with FA{fa_version} "
                f"on {fingerprint.get('name', 'unknown device')}"
            )
        return None
    if (
        suffix_length < 1
        or len(prefix_lengths) != shape.batch
        or any(n != shape.length or n < 0 for n in prefix_lengths)
    ):
        return FUSED_CONFIG if mode == "force_fused" else None
    config = beam_decode_tiles.static_fused_config(shape, suffix_length, capability)
    if mode == "force_fused":
        return config
    geometry = (shape.dtype, shape.heads, shape.kv_heads, shape.dim, shape.block_size)
    if (
        calibration is None
        or calibration.fingerprint != fingerprint
        or calibration.fa_version != fa_version
        or calibration.geometry != geometry
        or calibration.context != context
    ):
        return None

    return calibration.best(shape.batch, shape.width, shape.length, suffix_length, config)
