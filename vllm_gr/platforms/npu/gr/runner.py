# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Adapt GR scheduler frames and keep sampling paired with the owning stage."""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import output
from .config import resolve_options

if TYPE_CHECKING:
    from ..backend.worker.model_runner import AscendModelRunner


def initialize(runner: AscendModelRunner) -> None:
    """Resolve model-dependent options before allocating Beam resources."""
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.worker.runner import initialize_gr_attention

    gr = GRConfig.from_vllm_config(runner.vllm_config)
    if gr.beam_max_width is not None:
        options = resolve_options(runner.vllm_config, model=runner.get_model())
        runner.initialize_beam(gr, options, output_handler=output)
    initialize_gr_attention(runner)


def execute_model(runner: AscendModelRunner, scheduler_output):
    from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_STAGE_OUTPUT_ATTR
    from vllm_gr.v1.worker.runner import require_gr_runner

    execution = runner.beam_execution
    if execution is None:
        raise NotImplementedError("Ascend GR does not implement ordinary LLM sampling")
    require_gr_runner(runner)
    retire = getattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR, None)
    if retire is not None:
        owns_active = (
            execution.session is not None
            and execution.session.session_id == retire.session_id
            and execution.owner_generation == retire.owner_generation
        )
        result = execution.retire(scheduler_output)
        # Retirement consumes a failed dispatch when no sample follows.
        if owns_active and isinstance(runner._gr_pending_stage_sample, Exception):
            runner._gr_pending_stage_sample = False
        return result
    if getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None):
        if runner._gr_pending_stage_sample is not False:
            raise RuntimeError("GR sampling must consume the preceding stage")
        try:
            result = execution.execute(scheduler_output)
        except Exception as error:
            runner._gr_pending_stage_sample = error
            raise
        if result is None:
            runner._gr_pending_stage_sample = True
        return result
    if scheduler_output.total_num_scheduled_tokens:
        raise NotImplementedError("Ascend GR does not execute ordinary LLM requests")
    execution.cancel_finished(scheduler_output.finished_req_ids)
    return runner.empty_output()


def sample_tokens(runner: AscendModelRunner, grammar_output):
    pending = runner._gr_pending_stage_sample
    if pending is False:
        raise RuntimeError("No pending GR sampling stage")
    runner._gr_pending_stage_sample = False
    if isinstance(pending, Exception):
        raise pending
    if grammar_output is not None:
        raise NotImplementedError("Ascend GR does not support structured outputs")
    assert runner.beam_execution is not None
    return runner.beam_execution.sample()


def graph_status(runner: AscendModelRunner):
    status = runner.graph_status()
    shapes = status.get("decode_shapes", [])
    return {
        "full_dispatches": 0,
        "fallbacks": 0,
        **status,
        "captured": shapes,
        "captured_shapes": shapes,
        "fallback": {},
    }
