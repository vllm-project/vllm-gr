# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Dense HSTU ranking hooks for the official Ascend V2 ModelRunner."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

from vllm_gr.models.registry import ranking_gr_model
from vllm_gr.v1.worker import ranking_v2

_NPU_RANKING_PREPARE_MARKER = "_vllm_gr_npu_ranking_prepare_v2"
_NPU_RANKING_EXECUTE_MARKER = "_vllm_gr_npu_ranking_execute_v2"
_NPU_RANKING_SAMPLE_MARKER = "_vllm_gr_npu_ranking_sample_v2"
_NPU_RANKING_DUMMY_SAMPLER_MARKER = "_vllm_gr_npu_ranking_dummy_sampler_v2"


def make_patched_prepare_inputs_ranking_npu(original: Callable[..., Any]):
    if getattr(original, _NPU_RANKING_PREPARE_MARKER, False):
        return original

    @wraps(original)
    def patched_prepare_inputs(self: Any, *args: Any, **kwargs: Any) -> Any:
        batch = original(self, *args, **kwargs)
        if ranking_gr_model(getattr(self, "vllm_config", None)):
            ranking_v2.prepare_ranking_batch_v2(self, batch)
        return batch

    setattr(patched_prepare_inputs, _NPU_RANKING_PREPARE_MARKER, True)
    return patched_prepare_inputs


def make_patched_execute_model_ranking_npu(original: Callable[..., Any]):
    if getattr(original, _NPU_RANKING_EXECUTE_MARKER, False):
        return original

    @wraps(original)
    def patched_execute_model(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        if ranking_gr_model(getattr(self, "vllm_config", None)):
            ranking_v2.install_ranking_model_inputs_bridge(self)
            ranking_v2.record_ranking_requests_v2(self, scheduler_output)
            ranking_v2.forget_ranking_requests_v2(
                self, getattr(scheduler_output, "finished_req_ids", ())
            )
        return original(self, scheduler_output, *args, **kwargs)

    setattr(patched_execute_model, _NPU_RANKING_EXECUTE_MARKER, True)
    return patched_execute_model


def make_patched_sample_tokens_ranking_npu(original: Callable[..., Any]):
    if getattr(original, _NPU_RANKING_SAMPLE_MARKER, False):
        return original

    @wraps(original)
    def patched_sample_tokens(self: Any, grammar_output: Any, *args: Any, **kwargs: Any) -> Any:
        if ranking_gr_model(getattr(self, "vllm_config", None)):
            output = ranking_v2.maybe_return_ranking_output_v2(self)
            if output is not None:
                return output
        return original(self, grammar_output, *args, **kwargs)

    setattr(patched_sample_tokens, _NPU_RANKING_SAMPLE_MARKER, True)
    return patched_sample_tokens


def make_patched_dummy_sampler_run_ranking_npu(original: Callable[..., Any]):
    if getattr(original, _NPU_RANKING_DUMMY_SAMPLER_MARKER, False):
        return original

    @wraps(original)
    def patched_dummy_sampler_run(self: Any, hidden_states: Any) -> Any:
        if ranking_gr_model(getattr(self, "vllm_config", None)):
            return None
        return original(self, hidden_states)

    setattr(patched_dummy_sampler_run, _NPU_RANKING_DUMMY_SAMPLER_MARKER, True)
    return patched_dummy_sampler_run
