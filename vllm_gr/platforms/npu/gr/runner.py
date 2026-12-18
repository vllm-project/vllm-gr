# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Adapt GR scheduler frames and keep sampling paired with the owning stage."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..backend.beam.runner import AscendBeamExecution


def validation_frame(frame):
    """View the 0.34 native schedule through GR's current shared validator.

    There is no resumed-request path in this owned runner. Keep the small
    schema bridge local until the upstream GR 0.34 migration lands.
    """
    from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR

    cached = frame.scheduled_cached_reqs
    return SimpleNamespace(
        gr_stage_metadata=getattr(frame, GR_STAGE_OUTPUT_ATTR),
        num_scheduled_tokens=frame.num_scheduled_tokens,
        total_num_scheduled_tokens=frame.total_num_scheduled_tokens,
        scheduled_new_reqs=frame.scheduled_new_reqs,
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=cached.req_ids,
            num_computed_tokens=cached.num_computed_tokens,
            resumed_req_ids=(),
        ),
    )


class GRStageRunnerMixin:
    """GR lifecycle on the native runner, sharing its single Beam session."""

    if TYPE_CHECKING:
        _weights_valid: bool
        _gr_pending_stage_sample: bool | Exception
        beam_execution: AscendBeamExecution | None

        def graph_status(self): ...

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        if not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_STAGE_OUTPUT_ATTR

        if self.beam_execution is None:
            raise NotImplementedError("Ascend GR does not implement ordinary LLM sampling")
        from vllm_gr.v1.worker.runner import require_gr_runner

        require_gr_runner(self)
        if getattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR, None) is not None:
            return self.retire_gr_stage(scheduler_output)
        if getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None):
            # The native 0.34 input schema differs from the shared 0.30
            # worker_input copy contract. This runner owns native input state.
            if self._gr_pending_stage_sample is not False:
                raise RuntimeError("GR sampling must consume the preceding stage")
            try:
                result = self.execute_gr_stage(scheduler_output)
            except Exception as error:
                self._gr_pending_stage_sample = error
                raise
            if result is None:
                self._gr_pending_stage_sample = True
            return result
        if scheduler_output.total_num_scheduled_tokens:
            raise NotImplementedError("Ascend GR does not execute ordinary LLM requests")
        from vllm.v1.outputs import ModelRunnerOutput

        self.beam_execution.cancel_finished(scheduler_output.finished_req_ids)
        return ModelRunnerOutput(req_ids=[])

    def execute_gr_stage(self, scheduler_output, *_args, **_kwargs):
        assert self.beam_execution is not None
        return self.beam_execution.execute(scheduler_output)

    def retire_gr_stage(self, frame):
        from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR

        execution = self.beam_execution
        assert execution is not None
        metadata = getattr(frame, GR_RETIRE_OUTPUT_ATTR)
        owns_active = (
            execution.session is not None
            and execution.session.session_id == metadata.session_id
            and execution.owner_generation == metadata.owner_generation
        )
        result = execution.retire(frame)
        if owns_active:
            # The native adapter remembers execute exceptions until sample_tokens.
            # Retirement is the completion boundary when no sample follows.
            if isinstance(self._gr_pending_stage_sample, Exception):
                self._gr_pending_stage_sample = False
        return result

    def cancel_finished_gr(self, finished):
        assert self.beam_execution is not None
        self.beam_execution.cancel_finished(finished)

    def sample_gr_stage(self, grammar_output=None):
        if grammar_output is not None:
            raise NotImplementedError("Ascend GR does not support structured outputs")
        assert self.beam_execution is not None
        return self.beam_execution.sample()

    def sample_tokens(self, grammar_output=None):
        pending = self._gr_pending_stage_sample
        if pending is False:
            raise RuntimeError("No pending GR sampling stage")
        self._gr_pending_stage_sample = False
        if isinstance(pending, Exception):
            raise pending
        return self.sample_gr_stage(grammar_output)

    def gr_graph_status(self):
        status = self.graph_status()
        shapes = status.get("decode_shapes", [])
        return {
            "full_dispatches": 0,
            "fallbacks": 0,
            **status,
            "captured": shapes,
            "captured_shapes": shapes,
            "fallback": {},
        }
