# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Translate GR configuration into native Beam execution options."""

from __future__ import annotations

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.config.models import ConstraintBackendKind, runtime_constraint_table

from ..backend.config import read_execution_options, validate_unconstrained_steps


def resolve_options(config, *, model=None):
    """Resolve Ascend-only options from native additional_config."""
    gr = GRConfig.from_vllm_config(config)
    if gr.npu_decode_execution == "cascade":
        raise ValueError("Native Ascend V2 supports only XAttention (xllm)")
    options = read_execution_options(config)
    # Schedules already validate W[0] == K[0]. Their maxima can differ.
    if (
        gr.deployment.beam_width is None
        and gr.beam_max_width is not None
        and gr.beam_candidate_width not in (None, gr.beam_max_width)
    ):
        raise ValueError("For fixed-width Prefill, beam_candidate_width must equal beam_max_width")
    table = runtime_constraint_table(gr)
    canonical = table is not None and table.enabled
    if not canonical:
        validate_unconstrained_steps(gr)
    else:
        assert table is not None
        if table.backend not in (ConstraintBackendKind.AUTO, ConstraintBackendKind.PLATFORM):
            raise ValueError("Native Ascend constraints require backend: auto or platform")
        assert table.max_top_k is not None
        candidate_width = resolve_candidate_width(gr)
        if candidate_width > table.max_top_k:
            raise ValueError(
                f"candidate_width={candidate_width} exceeds constraint_table.max_top_k={table.max_top_k}"
            )
    if options.get("stage_lm_head") and not (canonical or gr.beam_sid_stage_vocab):
        raise ValueError("Stage LM Head needs a constraint or SID vocabulary")
    resolved = dict(options)
    if canonical or gr.beam_sid_stage_vocab:
        enabled = gr.deployment.npu_stage_lm_head and options.get("stage_lm_head", True)
        if model is not None and enabled:
            from ..backend.beam.projection import StageProjection

            enabled = StageProjection.supports(model)
        resolved["stage_lm_head"] = enabled
    return resolved
