# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Portable Beam admission limits and checks shared by frontends and EngineCore."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import partial
from typing import TYPE_CHECKING, Any

from vllm_gr.config import GRConfig
from vllm_gr.config.beam_widths import final_retained_width
from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    SUPPORTED_BEAM_BATCH_SIZES,
    ConstraintMode,
    configured_constraint_mode,
    runtime_constraint_table,
)
from vllm_gr.platforms.errors import GRDeviceRequestError, UnsupportedBackendError

if TYPE_CHECKING:
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest


class _ResultWidthDefault(Enum):
    # Enum identity survives dataclasses.asdict() in vendor overrides.
    INHERIT = auto()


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
    supports_result_width: bool | _ResultWidthDefault = _ResultWidthDefault.INHERIT

    def resolve_result_width(self) -> BeamLimits:
        """Resolve the legacy default after the provider has built its limits."""
        if self.supports_result_width is _ResultWidthDefault.INHERIT:
            return replace(self, supports_result_width=self.supports_dynamic_width)
        return self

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
            or (
                type(self.supports_result_width) is not bool
                and self.supports_result_width is not _ResultWidthDefault.INHERIT
            )
        ):
            raise ValueError("Invalid Beam admission capabilities")
        if self.runner_generation not in ("v1", "v2"):
            raise ValueError("Invalid Beam admission runner_generation")
        budget = self.max_decode_rows
        if budget is not None and (type(budget) is not int or budget < 1):
            raise ValueError("Invalid Beam admission max_decode_rows")


def beam_limits(config: Any, *, platform: Any = None) -> BeamLimits:
    additional = getattr(config, "additional_config", None) or {}
    fields = additional.get("vllm_gr_limits")
    if fields is None:
        # Local callers use the selected integration. A remote frontend can
        # reconstruct the published snapshot without a hardware plugin.
        if platform is None:
            from vllm_gr.platforms import get_current_gr_platform

            platform = get_current_gr_platform()
        limits = platform.get_beam_limits(config)
    else:
        limits = BeamLimits(**fields)
    return limits.resolve_result_width()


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
    else:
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
    if configured_constraint_mode(gr) is ConstraintMode.NONE and not limits.supports_unconstrained:
        raise ValueError("The admitted GR platform does not support unconstrained beam_search")
    if request is not None:
        params = request.beam_params
        final_width = final_retained_width(params.beam_width, params.dynamic_beam_widths)
        error = _beam_width_options_error(
            limits,
            dynamic_widths=params.dynamic_beam_widths is not None,
            result_width=request.output_options.num_return_sequences != final_width,
        )
        if error is not None:
            raise GRDeviceRequestError(error)


def engine_request_validator(config: Any) -> Callable[[BeamBatchRequest], None] | None:
    """Bind the installed platform's optional check once during EngineCore startup."""
    from vllm_gr.platforms import get_current_gr_platform

    return partial(get_current_gr_platform().validate_gr_request, config)


def validate_decode_token_budget(request: BeamBatchRequest, config: Any) -> None:
    validate_beam_batch(request, beam_limits(config))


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


def _beam_width_options_error(
    limits: BeamLimits, *, dynamic_widths: bool, result_width: bool
) -> str | None:
    if dynamic_widths and not limits.supports_dynamic_width:
        return "The admitted GR platform does not support dynamic_beam_widths"
    if result_width and not limits.supports_result_width:
        return "The admitted GR platform does not support result_width"
    return None


def validate_beam_width_options(config: Any, *, dynamic_widths: bool, result_width: bool) -> None:
    error = _beam_width_options_error(
        beam_limits(config), dynamic_widths=dynamic_widths, result_width=result_width
    )
    if error is not None:
        raise ValueError(error)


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
