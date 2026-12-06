# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Measured latency curves for the native and single-launch CUDA Beam decode paths."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

from vllm_gr.v1.attention.backends.beam_prefix_policy import MIN_SPEEDUP

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True, slots=True)
class BeamDecodeConfig:
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int

    @property
    def graph_key(self) -> tuple[int, ...]:
        return (self.block_m, self.block_n, self.num_warps, self.num_stages)


FUSED_CONFIG = BeamDecodeConfig(block_m=32, block_n=128, num_warps=4, num_stages=2)

# Bump when the probed call, candidate configuration or measurement protocol changes.
_SCHEMA = 3
DecodeGeometry = tuple[str, int, int, int, int]  # dtype, Q heads, KV heads, head dim, page size
DecodeContext = tuple[int, int, str]  # native prefix bound, suffix capacity, KV layout


@dataclass(frozen=True, slots=True)
class DecodeTimes:
    native_us: float
    fused_us: float
    config: BeamDecodeConfig


DecodeTimings = dict[tuple[int, int, int], dict[int, DecodeTimes | None]]


def beam_decode_kv_layout(key: torch.Tensor, value: torch.Tensor) -> str:
    """Describe logical K/V strides and interleaving without reading device values."""
    shared = key.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
    separation = str(value.storage_offset() - key.storage_offset()) if shared else "separate"
    return f"{key.stride()}/{value.stride()}/{separation}"


@dataclass(frozen=True, slots=True)
class BeamDecodeCalibration:
    fingerprint: dict[str, Any]
    fa_version: int
    geometry: DecodeGeometry
    timings: DecodeTimings  # (batch, width, suffix length) -> prefix length -> measured costs
    context: DecodeContext | None = None

    def best(
        self,
        batch: int,
        width: int,
        prefix_length: int,
        suffix_length: int,
        config: BeamDecodeConfig,
    ) -> BeamDecodeConfig | None:
        points = self.timings.get((batch, width, suffix_length))
        if not points:
            return None
        if prefix_length not in points:
            # Interpolate the native and fused costs only between nearby measured lengths.
            lo = max((n for n in points if n < prefix_length), default=None)
            hi = min((n for n in points if n > prefix_length), default=None)
            if lo is None or hi is None or hi > 2 * lo:
                return None
            lower, upper = points[lo], points[hi]
            if lower is None or upper is None or lower.config != config or upper.config != config:
                # An unmeasured endpoint or a change of kernel tile breaks this interval.
                return None
            ratio = (prefix_length - lo) / (hi - lo)
            native = lower.native_us + (upper.native_us - lower.native_us) * ratio
            fused = lower.fused_us + (upper.fused_us - lower.fused_us) * ratio
        else:
            times = points[prefix_length]
            if times is None or times.config != config:
                return None
            native, fused = times.native_us, times.fused_us
        if any(not math.isfinite(t) or t <= 0 for t in (native, fused)):
            return None
        return config if native / fused >= MIN_SPEEDUP else None


def _cache_identity(
    fingerprint: dict[str, Any],
    fa_version: int,
    geometry: DecodeGeometry,
    context: DecodeContext | None,
) -> dict:
    return {
        "schema": _SCHEMA,
        "device": fingerprint,
        "fa_version": fa_version,
        "geometry": list(geometry),
        "context": list(context) if context is not None else None,
    }


def _cache_path(identity: dict, cache_dir: Path | None) -> Path:
    if cache_dir is None:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
        cache_dir = Path(base) / "vllm_gr" / "beam_decode"
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return cache_dir / f"{key}.json"


def _read_timings(path: Path, identity: dict) -> DecodeTimings:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or any(data.get(k) != v for k, v in identity.items()):
            return {}
        timings: DecodeTimings = {}
        for row in data["samples"]:
            batch, width, suffix, length = (row[k] for k in ("batch", "width", "suffix", "prefix"))
            if any(type(v) is not int or v < 1 for v in (batch, width, suffix)):
                return {}
            if type(length) is not int or length < 0:
                return {}
            group = timings.setdefault((batch, width, suffix), {})
            if length in group:
                return {}
            raw = row["us"]
            if raw is None:
                group[length] = None
                continue
            if (
                not isinstance(raw, list)
                or len(raw) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in raw)
            ):
                return {}
            tile = row["config"]
            if (
                not isinstance(tile, list)
                or len(tile) != 4
                or any(type(n) is not int or n <= 0 for n in tile)
            ):
                return {}
            group[length] = DecodeTimes(raw[0], raw[1], BeamDecodeConfig(*tile))
        return timings
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return {}


def load_decode_calibration(
    fingerprint: dict[str, Any],
    fa_version: int,
    geometry: DecodeGeometry,
    *,
    context: DecodeContext | None = None,
    cache_dir: Path | None = None,
) -> BeamDecodeCalibration | None:
    """Read a versioned per-device calibration before graph capture."""
    identity = _cache_identity(fingerprint, fa_version, geometry, context)
    timings = _read_timings(_cache_path(identity, cache_dir), identity)
    return (
        BeamDecodeCalibration(fingerprint, fa_version, geometry, timings, context)
        if timings
        else None
    )


def store_decode_calibration(
    calibration: BeamDecodeCalibration, *, cache_dir: Path | None = None
) -> None:
    """Merge newly probed shapes and publish one complete snapshot for concurrent readers."""
    import fcntl

    identity = _cache_identity(
        calibration.fingerprint, calibration.fa_version, calibration.geometry, calibration.context
    )
    path = _cache_path(identity, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        timings = _read_timings(path, identity)
        for key, points in calibration.timings.items():
            timings.setdefault(key, {}).update(points)
        samples = [
            dict(
                batch=batch,
                width=width,
                suffix=suffix,
                prefix=length,
                us=[costs.native_us, costs.fused_us] if costs is not None else None,
                config=costs.config.graph_key if costs is not None else None,
            )
            for (batch, width, suffix), points in sorted(timings.items())
            for length, costs in sorted(points.items())
        ]
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
            temp_path = Path(tmp.name)
            try:
                json.dump({**identity, "samples": samples}, tmp, indent=2, allow_nan=False)
                tmp.write("\n")
                tmp.flush()
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)
