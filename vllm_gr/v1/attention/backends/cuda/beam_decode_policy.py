# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve a single-launch Beam decode configuration from host metadata."""

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from vllm_gr.v1.attention.backends import beam_prefix_policy
from vllm_gr.v1.attention.backends.beam_prefix_policy import PrefixShape
from vllm_gr.v1.attention.backends.cuda import beam_decode_tiles
from vllm_gr.v1.attention.backends.cuda.beam_decode_profiles import (
    FUSED_CONFIG,
    BeamDecodeCalibration,
    BeamDecodeConfig,
    DecodeContext,
)

__all__ = [
    "BeamDecodeConfig",
    "FUSED_CONFIG",
    "cached_stage_decode_plan",
    "resolve_beam_decode_plan",
]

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


class _StageDecodePlans:
    """Bounded per-context cache for one device and startup calibration snapshot."""

    def __init__(self, fingerprint: dict[str, Any], calibration: BeamDecodeCalibration | None):
        self.fingerprint = fingerprint
        self.calibration = calibration

        @lru_cache(maxsize=256)
        def select(
            lengths: tuple[int, ...],
            suffix: int,
            width: int,
            heads: int,
            kv_heads: int,
            dim: int,
            dtype: Any,
            block_size: int,
            model_bound: int,
            capacity: int,
            mode: str,
            version: int,
        ) -> tuple[int, BeamDecodeConfig | None]:
            shape = PrefixShape(
                len(lengths), width, max(lengths), heads, kv_heads, dim, str(dtype), block_size
            )
            execution = (
                (model_bound, capacity, calibration.context[2])
                if calibration is not None and calibration.context is not None
                else None
            )
            config = resolve_beam_decode_plan(
                shape,
                prefix_lengths=lengths,
                suffix_length=suffix,
                fa_version=version,
                fingerprint=fingerprint,
                mode=mode,
                calibration=calibration,
                context=execution,
            )
            return version, config

        self.select = select


def cached_stage_decode_plan(
    context: Any,
    calibration: BeamDecodeCalibration | None,
    *,
    device_index: int | None,
    explicit_version: int | None,
    prefix_lengths: Sequence[int],
    suffix_length: int,
    width: int,
    heads: int,
    kv_heads: int,
    block_size: int,
    model_bound: int,
    mode: str,
) -> tuple[int | None, BeamDecodeConfig | None]:
    """Reuse both fused and native decisions across sessions sharing a CUDA context."""
    versions = beam_prefix_policy.available_prefix_versions(device_index)
    version = explicit_version
    dim = context.pools[0].unshared_key.shape[-1]
    if version is None and versions:
        if len(versions) == 1:
            version = versions[0]
        else:
            from vllm.v1.attention.backends.fa_utils import get_flash_attn_version

            version = get_flash_attn_version(head_size=dim)
    if version is None or version not in versions:
        return version, None

    # Each device index owns a persistent fingerprint from device_fingerprint's LRU.
    fingerprint = beam_prefix_policy.device_fingerprint(device_index)
    plans = getattr(context, "_beam_decode_plans", None)
    if (
        plans is None
        or plans.calibration is not calibration
        or plans.fingerprint is not fingerprint
    ):
        plans = context._beam_decode_plans = _StageDecodePlans(fingerprint, calibration)
    return plans.select(
        tuple(prefix_lengths),
        suffix_length,
        width,
        heads,
        kv_heads,
        dim,
        context.dtype,
        block_size,
        model_bound,
        context.max_decode_steps,
        mode,
        version,
    )
