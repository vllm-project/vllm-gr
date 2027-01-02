# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Portable Beam admission limits and checks shared by frontends and EngineCore."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from ctypes import c_float
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.config.beam_widths import stage_candidate_width
from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    SUPPORTED_BEAM_BATCH_SIZES,
    ConstraintMode,
    configured_constraint_mode,
    runtime_constraint_table,
)
from vllm_gr.platforms.errors import GRDeviceRequestError, UnsupportedBackendError

if TYPE_CHECKING:
    from vllm_gr.models.beam_model_spec import BeamModelSpec
    from vllm_gr.platforms.interface import GRPlatform
    from vllm_gr.v1.beam.batch_contracts import BeamBatchParams, BeamBatchRequest

BeamExecutionMode = Literal["default", "prefill_only", "hybrid_decode"]
GDNStateOwner = Literal["native", "session"]


@dataclass(frozen=True, slots=True)
class BeamLimits:
    """Hardware placement and the native runner's Decode row budget."""

    device_type: str | None
    max_decode_rows: int | None
    retain_candidate_widths: bool
    constraint_backend: str | None
    runner_generation: str
    local_kv_heads: int | None
    head_size: int | None
    platform_class: str | None = None
    supports_unconstrained: bool = False
    supports_dynamic_width: bool = False
    supports_sid_stage_vocab: bool = False
    execution_mode: BeamExecutionMode = "default"
    gdn_state_owner: GDNStateOwner = "native"
    requires_fixed_prefill_widths: bool = False
    requires_fp32_temperature: bool = False

    def uses_retained_widths(self, config: Any) -> bool:
        options = config.deployment
        return (
            self.retain_candidate_widths
            and options.candidate_width is not None
            and options.candidate_width == options.beam_width
        )

    def __post_init__(self) -> None:
        if self.device_type is not None and not isinstance(self.device_type, str):
            raise ValueError("Invalid Beam admission device_type")
        if type(self.retain_candidate_widths) is not bool:
            raise ValueError("Invalid Beam admission retain_candidate_widths")
        if self.constraint_backend is not None and not isinstance(self.constraint_backend, str):
            raise ValueError("Invalid Beam admission constraint_backend")
        if (
            type(self.supports_unconstrained) is not bool
            or type(self.supports_dynamic_width) is not bool
            or type(self.supports_sid_stage_vocab) is not bool
            or type(self.requires_fixed_prefill_widths) is not bool
            or type(self.requires_fp32_temperature) is not bool
        ):
            raise ValueError("Invalid Beam admission capabilities")
        if self.execution_mode not in ("default", "prefill_only", "hybrid_decode"):
            raise ValueError("Invalid Beam admission execution_mode")
        if self.gdn_state_owner not in ("native", "session"):
            raise ValueError("Invalid Beam admission gdn_state_owner")
        if self.runner_generation not in ("v1", "v2"):
            raise ValueError("Invalid Beam admission runner_generation")
        budget = self.max_decode_rows
        if budget is not None and (type(budget) is not int or budget < 1):
            raise ValueError("Invalid Beam admission max_decode_rows")


def beam_limits(config: Any, *, platform: Any = None) -> BeamLimits:
    additional = getattr(config, "additional_config", None) or {}
    fields = additional.get("vllm_gr_limits")
    if fields is not None:
        return BeamLimits(**fields)
    # Local pre-admission callers use the selected integration. Remote frontends
    # carry the published snapshot above and do not need a hardware plugin.
    from vllm_gr.platforms import get_current_gr_platform

    if platform is None:
        platform = get_current_gr_platform()
    return get_local_beam_limits(config, platform)


def get_local_beam_limits(config: Any, platform: GRPlatform) -> BeamLimits:
    """Resolve the active platform independently of a transported snapshot."""
    if (
        getattr(getattr(config, "model_config", None), "is_hybrid", False)
        and GRConfig.from_vllm_config(config).beam_max_width is not None
    ):
        limits, _ = _get_hybrid_beam_limits(config, platform)
        return limits
    return platform.get_beam_limits(config)


def _get_hybrid_beam_limits(config: Any, platform: GRPlatform) -> tuple[BeamLimits, BeamModelSpec]:
    from vllm_gr.models import get_beam_model_spec

    model_spec = get_beam_model_spec(config.model_config)
    execution_mode = platform.get_hybrid_beam_execution_mode(config, model_spec)
    if execution_mode not in ("prefill_only", "hybrid_decode"):
        raise ValueError(
            f"{platform.backend_id} does not support hybrid Beam for {model_spec.architecture} "
            "with this model configuration"
        )
    limits = platform.get_beam_limits(config)
    return replace(limits, execution_mode=execution_mode), model_spec


def verify_hybrid_beam_limits(config: Any) -> BeamModelSpec:
    """Recheck local support in EngineCore, the Scheduler and the Worker before binding caches."""
    from vllm_gr.platforms import get_current_gr_platform

    local, model_spec = _get_hybrid_beam_limits(config, get_current_gr_platform())
    if (getattr(config, "additional_config", None) or {}).get("vllm_gr_limits") is not None:
        published = beam_limits(config)
        if (
            published.platform_class != local.platform_class
            or published.execution_mode != local.execution_mode
            or published.gdn_state_owner != local.gdn_state_owner
            or published.requires_fixed_prefill_widths != local.requires_fixed_prefill_widths
            or published.requires_fp32_temperature != local.requires_fp32_temperature
        ):
            raise ValueError("Hybrid Beam admission policy differs from the published limits")
    return model_spec


def validate_gr_generation_budget(gr_config: GRConfig, max_tokens: int) -> None:
    """Fix constrained SID length to table depth; otherwise bound it by capacity."""
    table = runtime_constraint_table(gr_config)
    if table is not None and table.enabled and max_tokens != CONSTRAINT_TABLE_MAX_DECODE_STEPS:
        raise ValueError(
            f"effective generation length {max_tokens} must equal {table.format} depth "
            f"({CONSTRAINT_TABLE_MAX_DECODE_STEPS})"
        )
    if max_tokens > gr_config.beam_max_decode_steps:
        raise ValueError(
            f"Decode steps {max_tokens} exceed runtime limit {gr_config.beam_max_decode_steps}"
        )


def validate_gr_batch_size(gr_config: GRConfig, count: int) -> None:
    """Apply the engine's exact prompt counts on every backend, even with graphs off."""
    sizes = gr_config.deployment.beam_batch_sizes
    if count not in sizes:
        raise ValueError(
            f"Beam batch size {count} is not in gr.beam_batch_sizes={list(sizes)}. "
            "List every required prompt count explicitly at startup."
        )


def decode_budget_error(
    limits: BeamLimits,
    *,
    batch_size: int,
    steps: int,
    beam_width: int,
    dynamic_beam_widths: Sequence[int] | None,
) -> str | None:
    """Check the resolved request's peak Decode input rows for HTTP and EngineCore."""
    budget = limits.max_decode_rows
    if budget is None or steps <= 1:
        return None
    # Prefill produces the first winners. Each remaining invocation consumes
    # the preceding stage's winners; the final output is never a model input.
    input_width = beam_width if dynamic_beam_widths is None else max(dynamic_beam_widths[:-1])
    physical_tokens = batch_size * input_width
    if physical_tokens > budget:
        device = limits.device_type.upper() if limits.device_type else "Native"
        return (
            f"{device} Beam Decode requires {physical_tokens} physical tokens "
            f"(batch_size={batch_size} * peak_input_width={input_width}), "
            f"exceeding max_num_batched_tokens={budget}; increase the token budget "
            "or reduce the batch size or Decode input widths"
        )
    return None


def validate_session_gdn_request(config: Any, gr: GRConfig, request: BeamBatchRequest) -> None:
    """Apply the session-owned Beam plan even without a local platform plugin."""
    if len(request.items) != 1:
        raise GRDeviceRequestError("Session GDN supports one prompt per request")
    params = request.beam_params
    widths = params.dynamic_beam_widths or (params.beam_width,) * params.max_tokens
    if not config.model_config.enforce_eager:
        # The frontend has already appended any SID begin token.
        plan = gr.deployment
        buckets = plan.prefill_token_buckets
        assert buckets and len(buckets) == 1
        tokens = request.items[0].request.prompt_token_ids
        if tokens is None or len(tokens) != buckets[0]:
            raise GRDeviceRequestError(f"Beam graph requires exactly {buckets[0]} prompt tokens")
        if params.max_tokens != gr.beam_max_decode_steps:
            raise GRDeviceRequestError("Beam graph requires three generation stages")
        expected = plan.beam_width or (gr.beam_max_width,) * params.max_tokens
        candidates = params.per_parent_beam_widths
        if candidates is None:
            scalar = params.candidate_width
            candidates = widths if scalar is None else (scalar,) * params.max_tokens
        if (
            params.beam_width != gr.beam_max_width
            or widths != expected
            or candidates != (plan.candidate_width or expected)
        ):
            raise GRDeviceRequestError("Request differs from the captured Beam schedule")
    if params.beam_width != gr.beam_max_width:
        raise GRDeviceRequestError("Session GDN requires the deployed Beam width")
    if gr.beam_max_decode_steps == 1 and (
        widths[0] != gr.beam_max_width
        or stage_candidate_width(
            widths[0], params.candidate_width, params.per_parent_beam_widths, 0
        )
        != resolve_candidate_width(gr)
    ):
        raise GRDeviceRequestError("Prefill requires fixed Beam and candidate widths")
    validate_candidate_capacity(gr, params)


def validate_candidate_capacity(gr: GRConfig, params: BeamBatchParams) -> None:
    """Bound candidate workspaces and SID lookups independently of retained widths."""
    per_parent = params.per_parent_beam_widths
    if (
        per_parent is None
        and params.dynamic_beam_widths is None
        and params.candidate_width not in (None, params.beam_width)
    ):
        raise GRDeviceRequestError("For fixed-width Prefill, candidate_width must equal beam_width")
    table = runtime_constraint_table(gr)
    capacity = candidate_capacity(gr)
    retained = params.dynamic_beam_widths or (params.beam_width,) * (
        len(per_parent) if per_parent else 1
    )
    for stage, width in enumerate(retained):
        k = stage_candidate_width(width, params.candidate_width, per_parent, stage)
        if k > capacity:
            raise GRDeviceRequestError(
                f"Stage {stage} candidate_width={k} exceeds Beam workspace capacity {capacity}"
            )
    if table is not None and table.enabled:
        # The table bounds the requested K before the workspace clamps it to survivors.
        requested = per_parent or (
            (params.candidate_width,) if params.candidate_width is not None else retained
        )
        assert table.max_top_k is not None
        peak = max(requested)
        if peak > table.max_top_k:
            raise GRDeviceRequestError(
                f"candidate_width={peak} exceeds constraint_table.max_top_k={table.max_top_k}"
            )


def candidate_capacity(gr: GRConfig) -> int:
    """The number of columns allocated for each Beam row."""
    assert gr.beam_max_width is not None
    return max(gr.beam_max_width, resolve_candidate_width(gr))


def validate_fp32_temperature(temperature: float, device_type: str | None) -> None:
    """Keep a positive temperature distinct from the worker's zero sentinel."""
    if temperature > 0:
        value = c_float(temperature).value
        if not math.isfinite(value) or value == 0:
            device = device_type.upper() if device_type else "Native"
            raise GRDeviceRequestError(
                f"{device} beam_search requires positive temperature "
                "to be representable as a finite nonzero float32 value"
            )


def validate_beam_batch(request: BeamBatchRequest, limits: BeamLimits) -> None:
    params = request.beam_params
    error = decode_budget_error(
        limits,
        batch_size=len(request.items),
        steps=params.max_tokens,
        beam_width=params.beam_width,
        dynamic_beam_widths=params.dynamic_beam_widths,
    )
    if error is not None:
        raise ValueError(error)


def validate_gr_device_config(
    config: Any,
    request: BeamBatchRequest | None = None,
    *,
    platform_validator: Callable[[BeamBatchRequest], None] | None = None,
) -> None:
    """Check execution support without importing a device runtime."""
    limits = beam_limits(config)
    gr = GRConfig.from_vllm_config(config)
    if gr.beam_sid_stage_vocab and not limits.supports_sid_stage_vocab:
        raise ValueError("The admitted GR platform does not support beam.sid_stage_vocab")
    if platform_validator is not None and request is not None:
        # Worker readiness already bound the engine's active platform.
        platform_validator(request)
    elif limits.execution_mode == "default" or "vllm_gr_limits" not in (
        getattr(config, "additional_config", None) or {}
    ):
        # A hybrid Beam frontend may have no device plugin. EngineCore
        # applies its bound request validator independently of the frontend.
        from vllm_gr.platforms import get_current_gr_platform

        try:
            platform = get_current_gr_platform()
        except UnsupportedBackendError:
            platform = None
        same_platform = (
            platform is not None
            and limits.platform_class
            == f"{type(platform).__module__}.{type(platform).__qualname__}"
        )
        if same_platform and platform is not None:
            platform.validate_gr_request(config, request)
    elif limits.requires_fp32_temperature and request is not None:
        # Direct Scheduler submissions can have only the published limits.
        validate_fp32_temperature(request.beam_params.temperature, limits.device_type)
    if configured_constraint_mode(gr) is ConstraintMode.NONE and not limits.supports_unconstrained:
        raise ValueError("The admitted GR platform does not support unconstrained beam_search")
    if (
        not limits.supports_dynamic_width
        and request is not None
        and (
            request.beam_params.dynamic_beam_widths is not None
            or request.output_options.num_return_sequences != request.beam_params.beam_width
        )
    ):
        raise GRDeviceRequestError("The admitted GR platform does not support dynamic Beam widths")


def engine_request_validator(config: Any) -> Callable[[BeamBatchRequest], None] | None:
    """Bind the installed platform's optional check once during EngineCore startup."""
    from vllm_gr.platforms import get_current_gr_platform

    return partial(get_current_gr_platform().validate_gr_request, config)


def active_sequence_limit(scheduler_config: Any, *, default: int) -> int:
    """Resolve the native Scheduler admission limit from its configuration."""
    active = getattr(scheduler_config, "max_num_active_seqs", None)
    if active is not None:
        return active
    return getattr(scheduler_config, "max_num_seqs", default)


def beam_execution_batch_limit(scheduler_config: Any) -> int:
    """Return the scheduler and protocol ceiling. Admission also requires an allowed size."""
    protocol_limit = max(SUPPORTED_BEAM_BATCH_SIZES)
    return min(protocol_limit, active_sequence_limit(scheduler_config, default=protocol_limit))


def validate_dynamic_width_support(config: Any) -> None:
    if not beam_limits(config).supports_dynamic_width:
        raise ValueError(
            "The admitted GR platform does not support dynamic_beam_widths or result_width"
        )


def validate_frontend_constraint_mode(
    config: Any, gr_config: GRConfig, catalog_strategy: str | None
) -> None:
    limits = beam_limits(config)
    if configured_constraint_mode(gr_config) is ConstraintMode.NONE:
        if not limits.supports_unconstrained:
            raise ValueError("The admitted GR platform does not support unconstrained beam_search")
        return

    table = runtime_constraint_table(gr_config)
    backend = limits.constraint_backend
    if backend is None:
        raise ValueError("The admitted GR platform does not support a canonical constraint table")
    if table is None or not table.enabled or table.backend.value != backend:
        raise ValueError(
            f"beam_search requires an enabled canonical {backend.upper()} constraint table"
        )
    if catalog_strategy is not None:
        raise ValueError("catalog_strategy is not applicable to the constraint_table backend")
