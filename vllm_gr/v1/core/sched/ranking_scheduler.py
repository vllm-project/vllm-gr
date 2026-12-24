# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Publish ranking-only request results and finish the native request."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler


def update_ranking_from_output(
    scheduler: Any,
    scheduler_output: Any,
    model_runner_output: Any,
) -> dict[int, Any]:
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
    from vllm.v1.request import RequestStatus

    prompt_logprobs = model_runner_output.prompt_logprobs_dict or {}
    num_scheduled_tokens = scheduler_output.num_scheduled_tokens
    request_ids = []
    for req_id in num_scheduled_tokens:
        request = scheduler.requests.get(req_id)
        if request is None or request.is_finished():
            continue
        request_ids.append(req_id)

    missing = [req_id for req_id in request_ids if req_id not in prompt_logprobs]
    if missing:
        raise ValueError(
            "Ranking output is missing candidate values for live requests: " + ", ".join(missing)
        )

    for req_id in request_ids:
        request = scheduler.requests[req_id]
        request.num_in_flight_tokens = max(
            0,
            request.num_in_flight_tokens - int(num_scheduled_tokens[req_id]),
        )
        # AsyncScheduler reserves one sampled-token placeholder per step before
        # the model runs. Ranking-only requests terminate without producing that
        # token, so clear the reservation before native request cleanup.
        request.num_output_placeholders = 0
        request.spec_token_ids = []

    prefill_stats = {
        req_id: scheduler.requests[req_id].take_prefill_stats() for req_id in request_ids
    }
    finished_requests = (
        scheduler.finish_requests(
            request_ids,
            RequestStatus.FINISHED_STOPPED,
        )
        if request_ids
        else []
    )

    outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
    for request in finished_requests:
        req_id = request.request_id
        outputs[request.client_index].append(
            EngineCoreOutput(
                request_id=req_id,
                new_token_ids=[],
                new_prompt_logprobs_tensors=prompt_logprobs[req_id],
                finish_reason=FinishReason.STOP,
                events=request.take_events(),
                prefill_stats=prefill_stats.get(req_id),
            )
        )

    engine_core_outputs = {
        client_index: EngineCoreOutputs(outputs=client_outputs)
        for client_index, client_outputs in outputs.items()
    }
    finished_by_client = scheduler.finished_req_ids_dict
    if finished_by_client:
        for client_index, finished in finished_by_client.items():
            output = engine_core_outputs.get(client_index)
            if output is None:
                output = EngineCoreOutputs(outputs=[])
                engine_core_outputs[client_index] = output
            output.finished_requests = finished
        finished_by_client.clear()
    return engine_core_outputs


def _validate_ranking_request(request, vllm_config) -> None:
    from vllm_gr.v1.worker import ranking_common

    sampling_params = getattr(request, "sampling_params", None)
    params = ranking_common.ranking_request_params(sampling_params)
    ranking_common.validate_ranking_sampling_params(sampling_params)
    ranking_common.ranking_candidate_num(params)
    ranking_common.ranking_uids(
        params,
        user_vocab_size=ranking_common.ranking_user_vocab_size(vllm_config),
    )


def _is_ranking_scheduler(scheduler: Any) -> bool:
    from vllm_gr.models.registry import ranking_gr_model

    return ranking_gr_model(getattr(scheduler, "vllm_config", None))


class RankingSchedulerMixin(Scheduler):
    """Complete dense ranking requests on top of the native scheduler, without patching it."""

    def add_request(self, request):
        if _is_ranking_scheduler(self):
            _validate_ranking_request(request, self.vllm_config)
        return super().add_request(request)

    def update_from_output(self, scheduler_output, model_runner_output):
        prompt_logprobs = getattr(model_runner_output, "prompt_logprobs_dict", None)
        if _is_ranking_scheduler(self) and prompt_logprobs is not None:
            return update_ranking_from_output(self, scheduler_output, model_runner_output)
        return super().update_from_output(scheduler_output, model_runner_output)


class RankingScheduler(RankingSchedulerMixin, Scheduler):
    """Native synchronous scheduler with dense ranking completion."""


class AsyncRankingScheduler(RankingSchedulerMixin, AsyncScheduler):
    """Native asynchronous scheduler with dense ranking completion."""
