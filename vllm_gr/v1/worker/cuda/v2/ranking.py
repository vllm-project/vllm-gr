# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Dense ranking hooks for the native CUDA V2 ModelRunner."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

import torch
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

from vllm_gr.models.registry import ranking_gr_model
from vllm_gr.v1.worker import ranking_v2

_CUDA_RANKING_PREPARE_MARKER = "_vllm_gr_cuda_ranking_prepare_v2"
_CUDA_RANKING_EXECUTE_MARKER = "_vllm_gr_cuda_ranking_execute_v2"
_CUDA_RANKING_ADD_MARKER = "_vllm_gr_cuda_ranking_add_v2"
_CUDA_RANKING_SAMPLE_MARKER = "_vllm_gr_cuda_ranking_sample_v2"


class _CudaAsyncRankingOutput(AsyncModelRunnerOutput):
    """Fence candidate-score D2H before the native output consumer runs."""

    def __init__(self, runner: Any, output: ModelRunnerOutput, prompt_logprobs):
        self.model_runner_output = output
        self._source_tensors = prompt_logprobs
        self.copy_event = torch.Event()
        stream = torch.accelerator.current_stream(runner.device)
        self.prompt_logprobs = {
            req_id: values.to_cpu_nonblocking() for req_id, values in prompt_logprobs.items()
        }
        for values in prompt_logprobs.values():
            values.logprob_token_ids.record_stream(stream)
            values.logprobs.record_stream(stream)
            values.selected_token_ranks.record_stream(stream)
        self.copy_event.record(stream)

    def get_kv_connector_output(self):
        return self.model_runner_output.kv_connector_output

    def get_output(self):
        self.copy_event.synchronize()
        self.model_runner_output.prompt_logprobs_dict = self.prompt_logprobs
        self._source_tensors = None
        return self.model_runner_output


def make_patched_prepare_inputs(original: Callable[..., Any]):
    if getattr(original, _CUDA_RANKING_PREPARE_MARKER, False):
        return original

    @wraps(original)
    def patched_prepare_inputs(self: Any, *args: Any, **kwargs: Any) -> Any:
        batch = original(self, *args, **kwargs)
        if ranking_gr_model(getattr(self, "vllm_config", None)):
            ranking_batch = ranking_v2.prepare_ranking_batch_v2(self, batch)
            setattr(batch, ranking_v2._RANKING_BATCH_ATTR, ranking_batch)
        return batch

    setattr(patched_prepare_inputs, _CUDA_RANKING_PREPARE_MARKER, True)
    return patched_prepare_inputs


def make_patched_execute_model(original: Callable[..., Any]):
    if getattr(original, _CUDA_RANKING_EXECUTE_MARKER, False):
        return original

    @wraps(original)
    def patched_execute_model(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        if ranking_gr_model(getattr(self, "vllm_config", None)):
            ranking_v2.install_ranking_model_inputs_bridge(self)
            ranking_v2.forget_ranking_requests_v2(
                self, getattr(scheduler_output, "finished_req_ids", ())
            )
        return original(self, scheduler_output, *args, **kwargs)

    setattr(patched_execute_model, _CUDA_RANKING_EXECUTE_MARKER, True)
    return patched_execute_model


def make_patched_add_requests(original: Callable[..., Any]):
    if getattr(original, _CUDA_RANKING_ADD_MARKER, False):
        return original

    @wraps(original)
    def patched_add_requests(self: Any, scheduler_output: Any) -> Any:
        if ranking_gr_model(getattr(self, "vllm_config", None)):
            ranking_v2.record_ranking_requests_v2(self, scheduler_output)
        return original(self, scheduler_output)

    setattr(patched_add_requests, _CUDA_RANKING_ADD_MARKER, True)
    return patched_add_requests


def make_patched_sample_tokens(original: Callable[..., Any]):
    if getattr(original, _CUDA_RANKING_SAMPLE_MARKER, False):
        return original

    @wraps(original)
    def patched_sample_tokens(self: Any, grammar_output: Any, *args: Any, **kwargs: Any) -> Any:
        output = ranking_v2.maybe_return_ranking_output_v2(
            self, async_output_factory=_CudaAsyncRankingOutput
        )
        if output is not None:
            return output
        return original(self, grammar_output, *args, **kwargs)

    setattr(patched_sample_tokens, _CUDA_RANKING_SAMPLE_MARKER, True)
    return patched_sample_tokens
