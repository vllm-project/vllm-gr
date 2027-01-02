# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Publish ranking-only request results and finish the native request."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_gr.v1.beam.batch_contracts import GRAdmissionError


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

    make_stats = getattr(scheduler, "make_stats", None)
    if callable(make_stats):
        perf_metrics = getattr(scheduler, "perf_metrics", None)
        perf_stats = None
        if perf_metrics and perf_metrics.is_enabled():
            perf_stats = perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)
        stats = make_stats(
            spec_decoding_stats=None,
            kv_connector_stats=None,
            cudagraph_stats=getattr(model_runner_output, "cudagraph_stats", None),
            perf_stats=perf_stats,
            ec_connector_stats=None,
        )
        if stats is not None:
            # Publish step statistics to one frontend even when no requests completed.
            if not engine_core_outputs:
                engine_core_outputs[0] = EngineCoreOutputs(outputs=[])
            stats.iteration_records = getattr(model_runner_output, "iteration_records", [])
            next(iter(engine_core_outputs.values())).scheduler_stats = stats
    return engine_core_outputs


def _validate_ranking_request(request, vllm_config) -> None:
    from vllm_gr.v1.worker import ranking_common

    if getattr(request, "resumable", False):
        raise GRAdmissionError("Dense ranking does not support resumable streaming requests")

    sampling_params = getattr(request, "sampling_params", None)
    try:
        params = ranking_common.ranking_request_params(sampling_params)
        ranking_common.validate_ranking_sampling_params(sampling_params)
        count = ranking_common.ranking_candidate_num(params)
        ranking_common.ranking_uids(
            params,
            user_vocab_size=ranking_common.ranking_user_vocab_size(vllm_config),
        )
        item_vocab_size = vllm_config.model_config.hf_config.embedding_config("item").vocab_size
    except ValueError as error:
        raise GRAdmissionError(str(error)) from error

    prompt_ids = getattr(request, "prompt_token_ids", None)
    if prompt_ids is None:
        raise GRAdmissionError("Dense ranking requires prompt token IDs")
    prompt_length = getattr(request, "num_prompt_tokens", len(prompt_ids))
    if len(prompt_ids) != prompt_length:
        raise GRAdmissionError("Ranking prompt token IDs must cover the entire prompt")
    max_model_len = getattr(vllm_config.model_config, "max_model_len", None)
    if max_model_len is not None and prompt_length > max_model_len:
        raise GRAdmissionError(
            f"Ranking prompt length {prompt_length} exceeds max_model_len={max_model_len}"
        )
    if count > prompt_length:
        raise GRAdmissionError(
            f"Ranking candidate_num={count} exceeds prompt token count={prompt_length}"
        )
    history_length = prompt_length - count
    if history_length % 2:
        raise GRAdmissionError("HSTU history must contain an even number of item and action tokens")
    for index in range(0, history_length, 2):
        item_id = prompt_ids[index]
        if not 0 <= item_id < item_vocab_size:
            raise GRAdmissionError(
                f"History item ID {item_id} is outside the HSTU item table [0, {item_vocab_size})"
            )
    for item_id in prompt_ids[-count:]:
        if not 0 <= item_id < item_vocab_size:
            raise GRAdmissionError(
                f"Candidate ID {item_id} is outside the HSTU item table [0, {item_vocab_size})"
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
