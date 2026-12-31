# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Normalize frontend Beam parameters and resolve deployment width defaults."""

from collections.abc import Sequence
from typing import Any

from msgspec.structs import asdict
from vllm.sampling_params import BeamSearchParams as NativeBeamSearchParams

from vllm_gr.config import GRConfig
from vllm_gr.config.beam_widths import (
    SUPPORTED_BEAM_WIDTH_SCHEDULE_STEPS,
    request_width_schedules,
)
from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchRequestError
from vllm_gr.sampling_params import BeamSearchParams
from vllm_gr.v1.beam.admission import BeamLimits, beam_limits


def resolve_request_widths(
    config: GRConfig, params: NativeBeamSearchParams, *, limits: BeamLimits
) -> BeamSearchParams:
    """Keep runtime capacity separate from request length and width schedules."""
    return resolve_beam_options(config, limits=limits, **asdict(params))


def resolve_beam_options(
    config: GRConfig,
    *,
    limits: BeamLimits,
    beam_width: int,
    max_tokens: int,
    dynamic_beam_widths: Sequence[int] | None = None,
    per_parent_beam_widths: Sequence[int] | None = None,
    result_width: int | None = None,
    **values: Any,
) -> BeamSearchParams:
    """Resolve inherited widths before validating a frontend's candidate schedule."""
    if config.beam_max_width is not None and beam_width != config.beam_max_width:
        raise BeamSearchRequestError(
            f"beam_width must equal the fixed runtime width {config.beam_max_width}"
        )
    options = config.deployment
    steps = (
        max_tokens
        - int(values.get("begin_token") is not None)
        - int(values.get("end_token") is not None)
    )
    retained_default, expanded_default = request_width_schedules(
        options.beam_width, options.candidate_width
    )

    def schedule(
        name: str, explicit: Sequence[int] | None, default: tuple[int, ...] | None
    ) -> list[int] | None:
        if explicit is not None:
            return list(explicit)
        if default is None:
            return None
        if steps not in SUPPORTED_BEAM_WIDTH_SCHEDULE_STEPS or steps > len(default):
            raise BeamSearchRequestError(
                f"{steps} effective generation steps cannot use the engine's "
                f"{len(default)}-entry {name} default; dynamic requests support "
                "one to three steps. Engine max_decode_steps is capacity, "
                "not a request schedule."
            )
        return list(default[:steps])

    retained = schedule("dynamic_beam_widths", dynamic_beam_widths, retained_default)
    expanded = schedule("per_parent_beam_widths", per_parent_beam_widths, expanded_default)
    if (
        per_parent_beam_widths is None
        and expanded == retained
        and limits.uses_retained_widths(config)
    ):
        expanded = None
    # Construction validates result_width against this request's final retained
    # width, and validates explicit schedules too. msgspec.replace skips that.
    return BeamSearchParams(
        beam_width=beam_width,
        max_tokens=max_tokens,
        dynamic_beam_widths=retained,
        per_parent_beam_widths=expanded,
        result_width=options.result_width if result_width is None else result_width,
        **values,
    )


def apply_beam_request_defaults(
    vllm_config: Any, params: NativeBeamSearchParams
) -> BeamSearchParams:
    return resolve_request_widths(
        GRConfig.from_vllm_config(vllm_config),
        params,
        limits=beam_limits(vllm_config),
    )
