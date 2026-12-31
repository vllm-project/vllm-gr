# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check GR Beam requests against native worker capacity."""

from __future__ import annotations

import math
from ctypes import c_float

from vllm_gr.config import GRConfig
from vllm_gr.config.beam_widths import stage_candidate_width
from vllm_gr.config.models import runtime_constraint_table
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.npu.gr.options import (
    candidate_capacity,
    validate_unconstrained_steps,
)
from vllm_gr.v1.beam.admission import candidate_table_limit_error


def validate_gr_request(config, request) -> None:
    if request is None:
        return  # Deployment capacity is validated by resolve_options.
    params = request.beam_params
    widths = params.per_parent_beam_widths
    if (
        widths is None
        and params.dynamic_beam_widths is None
        and params.candidate_width not in (None, params.beam_width)
    ):
        raise GRDeviceRequestError("For fixed-width Prefill, candidate_width must equal beam_width")
    gr = GRConfig.from_vllm_config(config)
    table = runtime_constraint_table(gr)
    constrained = table is not None and table.enabled
    if not constrained:
        validate_unconstrained_steps(gr, params.max_tokens)
    # The worker stores FP32 temperatures with or without a table.
    # Underflow would turn a positive value into the zero-temperature sentinel.
    if params.temperature > 0:
        temperature = c_float(params.temperature).value
        if not math.isfinite(temperature) or temperature == 0:
            raise GRDeviceRequestError(
                "NPU beam_search requires positive temperature "
                "to be representable as a finite nonzero float32 value"
            )
    capacity = candidate_capacity(gr)
    retained = params.dynamic_beam_widths or (params.beam_width,) * (len(widths) if widths else 1)
    for stage, width in enumerate(retained):
        k = stage_candidate_width(width, params.candidate_width, widths, stage)
        if k > capacity:
            raise GRDeviceRequestError(
                f"Stage {stage} candidate_width={k} exceeds Beam workspace capacity {capacity}"
            )
    if not constrained:
        return
    assert table is not None
    if widths is None:
        widths = (
            (params.candidate_width,)
            if params.candidate_width is not None
            else params.dynamic_beam_widths or (params.beam_width,)
        )
    assert table.max_top_k is not None
    error = candidate_table_limit_error(widths, table.max_top_k)
    if error:
        raise GRDeviceRequestError(error)
