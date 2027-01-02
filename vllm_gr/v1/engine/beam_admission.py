# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""EngineCore Beam admission checks."""

from __future__ import annotations

from typing import Any

from vllm_gr.config import GRConfig
from vllm_gr.config.execution import require_beam_config, validate_gr_core_backend
from vllm_gr.config.models import runtime_constraint_table
from vllm_gr.v1.beam.admission import (
    validate_decode_token_budget,
    validate_gr_batch_size,
    validate_gr_device_config,
    validate_gr_generation_budget,
)
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchParams,
    BeamBatchRequest,
    GRLocalAdmissionError,
    validate_gr_batch_routing,
)
from vllm_gr.v1.beam.dispatch import validate_dispatch_request


def _validate_candidate_widths(gr_config: GRConfig, params: BeamBatchParams) -> None:
    """An explicit per-parent schedule overrides the configured scalar K."""
    per_parent = params.per_parent_beam_widths
    widths = params.dynamic_beam_widths
    table = runtime_constraint_table(gr_config)
    if table is not None:
        # Check the declared K before the worker clamps it to the retained width.
        if per_parent is not None:
            required = max(per_parent)
        elif params.candidate_width is not None:
            required = params.candidate_width
        else:
            required = max(widths) if widths else params.beam_width
        assert table.max_top_k is not None
        if required > table.max_top_k:
            raise ValueError(
                f"candidate_width={required} exceeds constraint_table.max_top_k={table.max_top_k}"
            )

    # Without an override, the configured K must cover every stage width.
    configured = gr_config.beam_candidate_width
    if per_parent is not None or widths is None or configured is None:
        return
    for index, width in enumerate(widths):
        if width > configured:
            raise ValueError(
                f"vllm-gr gr.candidate_width={configured} is below "
                f"dynamic_beam_widths[{index}]={width}: each parent must supply at "
                "least as many candidates as the stage retains"
            )


def validate_gr_submission_route(request: BeamBatchRequest, config: Any) -> None:
    """Reject locally before registering a route or sending a GR-only message."""
    try:
        parallel = getattr(config, "parallel_config", None)
        validate_gr_batch_routing(request, parallel_config=parallel)
        require_beam_config(config)
        validate_gr_core_backend(config)
        if getattr(parallel, "data_parallel_size", 1) != 1:
            raise ValueError("GR Beam requires data_parallel_size=1")
    except ValueError as exc:
        raise GRLocalAdmissionError(str(exc)) from exc


def validate_gr_request(
    request: BeamBatchRequest, *, config: Any = None, trie_count: int | None = None
) -> None:
    """Enforce the same deployment limits at the frontend and on direct Core submissions."""
    validate_dispatch_request(request, trie_count=trie_count)
    validate_gr_batch_routing(request, parallel_config=getattr(config, "parallel_config", None))
    if config is not None:
        gr_config = GRConfig.from_vllm_config(config)
        validate_gr_batch_size(gr_config, len(request.items))
        validate_gr_generation_budget(gr_config, request.beam_params.max_tokens)
        _validate_candidate_widths(gr_config, request.beam_params)
        validate_decode_token_budget(request, config)


__all__ = [
    "validate_gr_batch_size",
    "validate_gr_device_config",
    "validate_gr_generation_budget",
    "validate_gr_request",
    "validate_gr_submission_route",
]
