# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Platform-neutral request and output handling for dense HSTU ranking."""

from __future__ import annotations

from functools import wraps
from typing import Any

import torch

from vllm_gr.models.registry import ranking_gr_model
from vllm_gr.v1.worker import ranking_common
from vllm_gr.v1.worker.ranking_common import RankingBatch

_V2_RANKING_REGISTRY_ATTR = "_gr_v2_ranking_params"
_MODEL_STATE_INPUTS_MARKER = "_vllm_gr_ranking_model_inputs_v2"
_MAX_RANKING_UIDS = 1


def _registry(runner: Any) -> dict[str, dict]:
    table = getattr(runner, _V2_RANKING_REGISTRY_ATTR, None)
    if table is None:
        table = {}
        setattr(runner, _V2_RANKING_REGISTRY_ATTR, table)
    return table


def record_ranking_requests_v2(runner: Any, scheduler_output: Any) -> None:
    table = _registry(runner)
    for new_req_data in scheduler_output.scheduled_new_reqs:
        sampling_params = new_req_data.sampling_params
        extra_args = getattr(sampling_params, "extra_args", None)
        params = extra_args.get("gr_params") if isinstance(extra_args, dict) else None
        if isinstance(params, dict):
            table[new_req_data.req_id] = params
        else:
            table.pop(new_req_data.req_id, None)


def forget_ranking_requests_v2(runner: Any, finished_req_ids: Any) -> None:
    table = getattr(runner, _V2_RANKING_REGISTRY_ATTR, None)
    if not table:
        return
    for req_id in finished_req_ids or ():
        table.pop(req_id, None)


def collect_ranking_batch_v2(runner: Any, input_batch: Any) -> RankingBatch | None:
    table = getattr(runner, _V2_RANKING_REGISTRY_ATTR, None)
    if not table:
        return None
    req_ids = input_batch.req_ids
    selected = [table.get(req_id) for req_id in req_ids]
    present = [params is not None for params in selected]
    if not any(present):
        return None
    if not all(present):
        raise ValueError("Ranking batches cannot mix requests with and without gr_params")

    query_start_loc = getattr(input_batch, "query_start_loc_np", None)
    if query_start_loc is None:
        query_start_loc = getattr(input_batch, "query_start_loc", None)
        if query_start_loc is None:
            raise ValueError("Ranking batch requires query_start_loc")
        query_start_loc = query_start_loc[: len(req_ids) + 1]
        if hasattr(query_start_loc, "tolist"):
            query_start_loc = query_start_loc.tolist()

    user_vocab_size = ranking_common.ranking_user_vocab_size(getattr(runner, "vllm_config", None))
    candidate_num = []
    uids = []
    candidate_ranges = []
    for index, params in enumerate(selected):
        count = ranking_common.ranking_candidate_num(params)
        request_uids = ranking_common.ranking_uids(params, user_vocab_size=user_vocab_size)
        if len(request_uids) > _MAX_RANKING_UIDS:
            raise ValueError(
                f"{type(runner).__name__} ranking supports at most "
                f"{_MAX_RANKING_UIDS} UID per request"
            )
        token_start = int(query_start_loc[index])
        token_end = int(query_start_loc[index + 1])
        if count > token_end - token_start:
            raise ValueError(
                f"Ranking request {req_ids[index]!r} candidate_num={count} exceeds "
                f"scheduled tokens={token_end - token_start}"
            )
        candidate_num.append(count)
        uids.append(request_uids[0])
        candidate_ranges.append((token_end - count, token_end))
    return RankingBatch(
        candidate_num=tuple(candidate_num),
        uids=tuple(uids),
        candidate_ranges=tuple(candidate_ranges),
    )


def install_ranking_model_inputs_bridge(runner: Any) -> None:
    """Expose ranking_batch as a direct model input.

    The batch is rebuilt from the runner's request table on every call rather
    than attached to the InputBatch: vLLM's InputBatch is a slotted dataclass
    and rejects new attributes.
    """

    model_state = getattr(runner, "model_state", None)
    if model_state is None:
        return
    original = model_state.prepare_inputs
    if getattr(original, _MODEL_STATE_INPUTS_MARKER, False):
        return

    @wraps(original)
    def prepare_inputs(input_batch: Any, req_states: Any) -> dict[str, Any]:
        model_inputs = original(input_batch, req_states)
        return {**model_inputs, "ranking_batch": collect_ranking_batch_v2(runner, input_batch)}

    setattr(prepare_inputs, _MODEL_STATE_INPUTS_MARKER, True)
    model_state.prepare_inputs = prepare_inputs


def prepare_ranking_batch_v2(runner: Any, input_batch: Any) -> RankingBatch | None:
    """Collect request facts and expose them as a direct model input."""

    ranking_batch = collect_ranking_batch_v2(runner, input_batch)
    if ranking_batch is None:
        return None
    install_ranking_model_inputs_bridge(runner)
    return ranking_batch


def _wrap_ranking_async_output(runner, output, prompt_logprobs, async_output_factory):
    scheduler_config = getattr(getattr(runner, "vllm_config", None), "scheduler_config", None)
    if not getattr(scheduler_config, "async_scheduling", False):
        return None
    if async_output_factory is None:
        raise RuntimeError("This platform does not support async HSTU ranking output")
    return async_output_factory(runner, output, prompt_logprobs)


def maybe_return_ranking_output_v2(
    runner: Any,
    hidden_states: Any = None,
    input_batch: Any = None,
    *,
    async_output_factory=None,
):
    """Build ranking output, delegating optional async D2H to the platform."""
    if not ranking_gr_model(getattr(runner, "vllm_config", None)):
        return None
    state = None
    if hidden_states is None or input_batch is None:
        state = getattr(runner, "execute_model_state", None)
        if state is None:
            return None

        hidden_states = state.hidden_states
        input_batch = state.input_batch

    ranking_batch = collect_ranking_batch_v2(runner, input_batch)
    if ranking_batch is None:
        # Ranking models also run synthetic profiling/warmup steps without
        # gr_params. Consume the runner state and return an output without
        # scores so the native sampler never receives candidate logits.
        if state is not None:
            runner.execute_model_state = None
        req_ids = list(getattr(input_batch, "req_ids", ()) or ())
        output = ranking_common.assemble_ranking_output(req_ids, {})
        async_output = _wrap_ranking_async_output(runner, output, {}, async_output_factory)
        return async_output if async_output is not None else output

    if not isinstance(hidden_states, torch.Tensor):
        raise TypeError("Ranking output must be a tensor")

    req_ids = list(input_batch.req_ids)
    if len(req_ids) != len(ranking_batch.candidate_ranges):
        raise ValueError("Ranking batch does not match the input request count")
    # The Ascend eager batch carries host token ids as a tuple; the native
    # vLLM batch carries a device tensor.
    token_ids = getattr(input_batch, "token_ids", None)
    prompt_logprobs = {}
    for index, req_id in enumerate(req_ids):
        start, end = ranking_batch.candidate_ranges[index]
        if token_ids is None:
            candidate_ids = input_batch.input_ids[start:end].to(torch.int32).unsqueeze(-1)
        else:
            candidate_ids = torch.tensor(
                token_ids[start:end],
                dtype=torch.int32,
                device=hidden_states.device,
            ).unsqueeze(-1)
        candidate_scores = hidden_states[start:end].reshape(end - start, -1)
        prompt_logprobs[req_id] = ranking_common.build_candidate_ranking_output(
            candidate_ids,
            candidate_scores,
        )

    output = ranking_common.assemble_ranking_output(req_ids, prompt_logprobs)
    if state is not None:
        runner.execute_model_state = None
    async_output = _wrap_ranking_async_output(runner, output, prompt_logprobs, async_output_factory)
    if async_output is not None:
        return async_output
    output.prompt_logprobs_dict = ranking_common.prompt_logprobs_to_cpu(prompt_logprobs)
    return output
