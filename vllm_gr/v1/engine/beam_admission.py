# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""EngineCore Beam admission checks."""

from __future__ import annotations

from typing import Any

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.config.beam_widths import uses_dynamic_beam
from vllm_gr.config.execution import require_beam_config
from vllm_gr.config.models import runtime_constraint_table
from vllm_gr.user_kv import USER_KV_EXTRA_ARG
from vllm_gr.v1.beam.admission import (
    BeamLimits,
    beam_limits,
    validate_beam_batch,
    validate_gr_batch_size,
    validate_gr_device_config,
    validate_gr_generation_budget,
    validate_session_gdn_request,
)
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchParams,
    BeamBatchRequest,
    GRLocalAdmissionError,
    validate_gr_batch_routing,
)
from vllm_gr.v1.beam.dispatch import validate_dispatch_request


def _validate_dynamic_candidate_widths(gr_config: GRConfig, params: BeamBatchParams) -> None:
    """An explicit per-parent schedule overrides the configured scalar K."""
    per_parent = params.per_parent_beam_widths
    if per_parent is not None:
        # Table capacity applies to the declared K, even when a stage retains fewer beams.
        table = runtime_constraint_table(gr_config)
        if table is None:
            return
        assert table.max_top_k is not None
        required = max(per_parent)
        if required > table.max_top_k:
            raise ValueError(
                f"candidate_width={required} exceeds constraint_table.max_top_k={table.max_top_k}"
            )
        return

    # Without an override, the configured K must cover every stage width.
    widths = params.dynamic_beam_widths
    configured = gr_config.beam_candidate_width
    if widths is None or configured is None:
        return
    for index, width in enumerate(widths):
        if width > configured:
            raise ValueError(
                f"vllm-gr gr.candidate_width={configured} is below "
                f"dynamic_beam_widths[{index}]={width}: each parent must supply at "
                "least as many candidates as the stage retains"
            )


def _validate_hybrid_request(
    request: BeamBatchRequest, gr_config: GRConfig, limits: BeamLimits
) -> None:
    params = request.beam_params
    if params.beam_width != gr_config.beam_max_width:
        raise ValueError(f"Hybrid Beam requires beam_width={gr_config.beam_max_width}")
    widths = params.dynamic_beam_widths
    per_parent = params.per_parent_beam_widths
    if (
        limits.execution_mode == "prefill_only"
        and not limits.requires_fixed_prefill_widths
        and (widths is not None or per_parent is not None)
    ):
        raise ValueError("Prefill-only Beam requires fixed beam_width and candidate_width")

    candidate_width = params.candidate_width
    if not uses_dynamic_beam(params.beam_width, widths, per_parent):
        # Fixed buffers use the prewarmed column count. Direct Core submissions
        # without a scalar K sample beam_width columns, even when configured K differs.
        candidate_width = candidate_width or params.beam_width
        if candidate_width < params.beam_width:
            raise ValueError("Fixed Hybrid Beam requires candidate_width >= beam_width at Prefill")
    configured = resolve_candidate_width(gr_config)
    if candidate_width is not None and candidate_width != configured:
        raise ValueError(f"Hybrid Beam requires candidate_width={configured}")

    if gr_config.user_kv.enabled:
        return
    for item in request.items:
        sampling_params = item.request.sampling_params
        if USER_KV_EXTRA_ARG in (getattr(sampling_params, "extra_args", None) or {}):
            raise ValueError("Hybrid Beam User KV requires gr.user_kv.enabled=True")


def validate_gr_submission_route(request: BeamBatchRequest, config: Any) -> None:
    """Reject locally before registering a route or sending a GR-only message."""
    try:
        validate_gr_batch_routing(request, parallel_config=getattr(config, "parallel_config", None))
        require_beam_config(config)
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
        _validate_dynamic_candidate_widths(gr_config, request.beam_params)
        limits = beam_limits(config)
        if limits.execution_mode in ("prefill_only", "hybrid_decode"):
            if limits.gdn_state_owner == "session":
                validate_session_gdn_request(config, gr_config, request)
            _validate_hybrid_request(request, gr_config, limits)
        validate_beam_batch(request, limits)


__all__ = [
    "validate_gr_batch_size",
    "validate_gr_device_config",
    "validate_gr_generation_budget",
    "validate_gr_request",
    "validate_gr_submission_route",
]
