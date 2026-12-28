# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-side CUDA Beam Decode planning and fused launch selection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from vllm_gr.config.models import DEFAULT_DEPLOYMENT
from vllm_gr.v1.attention.backends import beam_prefix_policy
from vllm_gr.v1.attention.backends.beam_prefix_policy import PrefixPlan, PrefixShape


class BeamDecodeStrictError(RuntimeError):
    """A requested fused Decode launch cannot be honored."""

    def __init__(
        self,
        reason: str,
        *,
        fa_version: int | None = None,
        requested_version: int | None = None,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.fa_version = fa_version
        self.requested_version = requested_version

    def __str__(self) -> str:
        message = f"gr.beam_decode_strict requires fused Beam Decode, got {self.reason}"
        if self.fa_version is not None:
            message += f" (FA{self.fa_version})"
        if self.requested_version is not None:
            message += f", requested FA{self.requested_version}"
        if self.reason == "segmented":
            message += ". Set gr.prefix_policy to 'off' to disable segmentation."
        return message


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


@dataclass(frozen=True, slots=True)
class BeamDecodePlan:
    """One stage decision, shared by graph lookup and every attention layer.

    Only a segmented prefix has a length bound. Fused selection may use live
    host lengths, but its captured launch depends only on the chosen tile.
    """

    shape: PrefixShape | None = None
    prefix: PrefixPlan | None = None
    config: BeamDecodeConfig | None = None
    reason: str | None = None
    native_graph: Literal["startup", "always"] | None = None

    def __post_init__(self) -> None:
        if self.prefix is not None and (
            self.config is not None or self.prefix.fa_version != 2 or self.prefix.segments <= 1
        ):
            raise ValueError("Expected a segmented FA2 prefix without a fused launch")
        if self.shape is None and (self.prefix is not None or self.config is not None):
            raise ValueError("Optimized Beam Decode requires a planned geometry")

    @property
    def kind(self) -> Literal["native", "segmented", "fused"]:
        if self.config is not None:
            return "fused"
        return "segmented" if self.prefix is not None else "native"

    @property
    def prefix_length_bucket(self) -> int:
        return self.shape.length if self.prefix is not None and self.shape is not None else 0

    @property
    def graph_variant(self) -> tuple[int, ...]:
        if self.config is not None:
            return (0, *self.config.graph_key)
        if self.prefix is not None:
            return (
                self.prefix_length_bucket,
                self.prefix.fa_version,
                self.prefix.num_splits,
                self.prefix.segments,
            )
        return ()

    def as_native(self, reason: str | None = None) -> BeamDecodePlan:
        """Remove specialization for startup capture or a rejected layer."""
        return BeamDecodePlan(reason=reason)

    def for_graph(self, *, strict: bool = False, startup: bool = False) -> BeamDecodePlan:
        """Choose the replay backend only when a graph is actually enabled."""
        if strict or self.native_graph is None:
            return self
        return self.as_native() if startup or self.native_graph == "always" else self

    def require_fused(self, fa_version: int | None = None) -> None:
        """Reject an incompatible plan before graph selection or dispatch."""
        if self.config is None:
            raise BeamDecodeStrictError(self.reason or self.kind, fa_version=fa_version)
        if fa_version is not None and self.config.fa_version != fa_version:
            raise BeamDecodeStrictError(
                "fa_version_mismatch",
                fa_version=self.config.fa_version,
                requested_version=fa_version,
            )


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
_SHORT_PREFIX_LIMIT = 2 * FUSED_CONFIG.block_n
# FA3's range scheduler keeps one-pass work for up to four 128-token tiles.
# Longer prefixes are the point where native FA3 can distribute the prefix
# across more thread blocks than the single fused CTA per query tile.
_SM90_LONG_PREFIX_LIMIT = 4 * _HOPPER_FA3.block_n


def _sm80_ctas_per_request(shape: PrefixShape) -> int:
    group = shape.heads // shape.kv_heads
    return shape.kv_heads * FUSED_CONFIG.query_tiles(shape.width, group)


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
    ctas = shape.batch * _sm80_ctas_per_request(shape)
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
        and shape.block_size in (16, 64)
        and shape.heads == 2 * shape.kv_heads
    ):
        return _HOPPER_FA3
    return None


def resolve_fused_plan(
    shape: PrefixShape,
    *,
    prefix_lengths: Sequence[int],
    suffix_length: int,
    fa_version: int | None,
    fingerprint: dict[str, Any],
    geometry_error: str = "unsupported_geometry",
) -> BeamDecodePlan:
    """Select a launch or return the native fallback and its diagnostic."""
    if fa_version is None:
        return BeamDecodePlan(reason="fa_unavailable")
    capability = tuple(fingerprint["capability"])
    if capability not in _SUPPORTED_FA:
        return BeamDecodePlan(reason="unsupported_device")
    if fa_version not in _SUPPORTED_FA[capability]:
        return BeamDecodePlan(reason="unsupported_fa_version")
    if (
        shape.dtype not in ("torch.float16", "torch.bfloat16")
        or shape.dim not in (64, 128)
        or min(shape.batch, shape.width, shape.heads, shape.kv_heads, shape.block_size) <= 0
        or shape.heads % shape.kv_heads
    ):
        return BeamDecodePlan(reason=geometry_error)

    if fa_version == 3:
        config = _tile_size_sm90(shape)
        if config is None:
            return BeamDecodePlan(reason="unsupported_geometry")
    elif (
        capability == (8, 0)
        and shape.length <= _SHORT_PREFIX_LIMIT
        and len(prefix_lengths) == shape.batch
        and all(n == shape.length for n in prefix_lengths)
    ):
        config = _tile_size_sm80(shape, suffix_length, fingerprint["sm_count"])
    else:
        # Unkeyed graph capture supplies no host lengths, so its tile stays universal.
        config = FUSED_CONFIG
    return BeamDecodePlan(shape=shape, config=config)


def segmented_prefix_fits(shape: PrefixShape, segments: int, columns: int) -> bool:
    """All virtual requests must fit in the allocated page table."""
    pages = -(-shape.length // shape.block_size)
    chunk = max(1, -(-pages // segments))
    return chunk * segments <= columns


def _prefer_native_graph(
    plan: BeamDecodePlan,
    shape: PrefixShape,
    *,
    prefix_lengths: Sequence[int],
    max_model_len: int,
    fingerprint: dict[str, Any],
    config: BeamDecodeConfig,
    long_prefix_limit: int,
) -> BeamDecodePlan:
    """Prefer native Graph replay when fused prefix work exceeds one wave.

    Eager dispatch never consults this host-side graph preference. Strict mode
    applies later through :meth:`BeamDecodePlan.for_graph`, so eligible fused
    plans remain fused there as well.
    """
    if len(prefix_lengths) != shape.batch:
        return plan
    group = shape.heads // shape.kv_heads
    ctas = shape.kv_heads * config.query_tiles(shape.width, group)
    sms = fingerprint.get("sm_count", 0)
    if not 0 < sms < shape.batch * ctas:
        return plan
    if shape.length > long_prefix_limit:
        long_requests = sum(n > long_prefix_limit for n in prefix_lengths)
        if long_requests * ctas > sms:
            return replace(plan, native_graph="always")
    if max_model_len > long_prefix_limit:
        return replace(plan, native_graph="startup")
    return plan


def resolve_beam_decode_plan(
    shape: PrefixShape,
    *,
    prefix_lengths: Sequence[int],
    suffix_length: int,
    max_model_len: int,
    block_table_columns: int,
    fa_version: int | None,
    fingerprint: dict[str, Any],
    enable_fused: bool = False,
    supported_versions: tuple[int, ...] = (),
    prefix_policy: str = DEFAULT_DEPLOYMENT.prefix_policy,
    prefix_min_chain_us: float = DEFAULT_DEPLOYMENT.prefix_min_chain_us,
    prefix_calibrations: dict | None = None,
) -> BeamDecodePlan:
    """Prefer a measured FA2 split, then an explicitly enabled fused launch.

    The calibration lookup uses a graph bucket. Fused tile selection must
    instead see the actual prefix lengths, including ragged and empty rows.
    """
    reason = None
    if prefix_policy == "auto" and fa_version == 2 and 2 in supported_versions:
        bucket = beam_prefix_policy.prefix_bucket(shape.length, shape.block_size, max_model_len)
        bounded = replace(shape, length=bucket)
        prefix = beam_prefix_policy.resolve_prefix_plan(
            bounded,
            default_version=fa_version,
            fingerprint=fingerprint,
            supported_versions=supported_versions,
            sm_count=fingerprint["sm_count"],
            policy=prefix_policy,
            min_chain_us=prefix_min_chain_us,
            calibrations=prefix_calibrations,
        )
        if prefix is not None and prefix.segments > 1:
            if segmented_prefix_fits(bounded, prefix.segments, block_table_columns):
                return BeamDecodePlan(shape=bounded, prefix=prefix)
            reason = "prefix_table_too_small"
    if not enable_fused:
        return BeamDecodePlan(reason=reason)
    plan = resolve_fused_plan(
        shape,
        prefix_lengths=prefix_lengths,
        suffix_length=suffix_length,
        fa_version=fa_version,
        fingerprint=fingerprint,
    )
    capability = tuple(fingerprint["capability"])
    if plan.config is not None and plan.config.fa_version == 3 and capability == (9, 0):
        # Hopper keeps Eager fused, but native Graph replay can distribute
        # long prefixes across thread blocks when the fused grid is too large.
        return _prefer_native_graph(
            plan,
            shape,
            prefix_lengths=prefix_lengths,
            max_model_len=max_model_len,
            fingerprint=fingerprint,
            config=_HOPPER_FA3,
            long_prefix_limit=_SM90_LONG_PREFIX_LIMIT,
        )

    if plan.config is not FUSED_CONFIG or capability != (8, 0):
        return plan

    # SM80 keeps the existing CTA-count preference, including its startup
    # warmup behavior and the distinction between Eager and Graph replay.
    return _prefer_native_graph(
        plan,
        shape,
        prefix_lengths=prefix_lengths,
        max_model_len=max_model_len,
        fingerprint=fingerprint,
        config=FUSED_CONFIG,
        long_prefix_limit=_SHORT_PREFIX_LIMIT,
    )
