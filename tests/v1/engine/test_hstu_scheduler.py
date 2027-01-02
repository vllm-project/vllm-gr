# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# mypy: disable-error-code="attr-defined,no-untyped-def,no-any-return,misc,arg-type,var-annotated,union-attr,return-value,func-returns-value,no-untyped-call,operator,index,valid-type,no-redef,has-type,type-arg"
"""Validate dense ranking requests and finish them without a sampled token."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, call, sentinel

import pytest
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.request import RequestStatus

from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
from vllm_gr.v1.core.sched import ranking_scheduler
from vllm_gr.v1.core.sched.ranking_scheduler import (
    RankingSchedulerMixin,
    update_ranking_from_output,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _request(key, client, *, finished=False):
    return NS(
        request_id=key,
        client_index=client,
        is_finished=lambda: finished,
        num_in_flight_tokens=3,
        num_output_placeholders=1,
        spec_token_ids=[2],
        take_events=Mock(return_value=[object()]),
        take_prefill_stats=Mock(return_value=object()),
    )


def test_terminal_output():
    reqs = {"a": _request("a", 0), "b": _request("b", 1)}

    def finish(request_ids, status):
        for key in request_ids:
            req = reqs[key]
            req.take_prefill_stats.assert_called_once_with()
            assert req.num_output_placeholders == 0
            assert req.spec_token_ids == []
        return [reqs[key] for key in request_ids]

    scheduler = NS(
        requests=reqs,
        finish_requests=Mock(side_effect=finish),
        finished_req_ids_dict={1: {"b"}, 2: {"old"}},
    )
    scores = {"b": object(), "a": object()}
    result = update_ranking_from_output(
        scheduler, NS(num_scheduled_tokens={"a": 6, "b": 2}), NS(prompt_logprobs_dict=scores)
    )

    scheduler.finish_requests.assert_called_once_with(["a", "b"], RequestStatus.FINISHED_STOPPED)
    assert scheduler.finished_req_ids_dict == {}
    assert set(result) == {0, 1, 2}
    assert reqs["a"].num_in_flight_tokens == 0
    assert reqs["b"].num_in_flight_tokens == 1
    for key, req in reqs.items():
        (item,) = result[req.client_index].outputs
        assert isinstance(item, EngineCoreOutput)
        assert item.request_id == key
        assert item.new_prompt_logprobs_tensors is scores[key]
        assert item.new_token_ids == []
        assert item.finish_reason == FinishReason.STOP
        req.take_events.assert_called_once_with()
        assert item.events == req.take_events.return_value
        assert item.prefill_stats is req.take_prefill_stats.return_value
    assert result[1].finished_requests == {"b"}
    assert result[2].outputs == []
    assert result[2].finished_requests == {"old"}


@pytest.fixture
def two_client_step():
    requests = {"a": _request("a", 2), "b": _request("b", 1)}
    scheduler = NS(
        requests=requests,
        finish_requests=Mock(return_value=list(requests.values())),
        finished_req_ids_dict={},
        make_stats=Mock(return_value=Mock()),
    )
    step = NS(num_scheduled_tokens={"a": 3, "b": 3})
    output = NS(
        prompt_logprobs_dict={"a": object(), "b": object()},
        iteration_records=[object()],
        cudagraph_stats=None,
    )
    return scheduler, step, output


def test_scheduler_stats_published_only_to_first_client(two_client_step):
    scheduler, step, output = two_client_step
    stats = scheduler.make_stats.return_value
    result = update_ranking_from_output(scheduler, step, output)

    scheduler.make_stats.assert_called_once_with(
        spec_decoding_stats=None,
        kv_connector_stats=None,
        cudagraph_stats=None,
        perf_stats=None,
        ec_connector_stats=None,
    )
    assert list(result) == [2, 1]
    assert isinstance(result[2], EngineCoreOutputs)
    assert result[2].scheduler_stats is stats
    assert result[1].scheduler_stats is None
    assert stats.iteration_records is output.iteration_records


def test_disabled_scheduler_stats_leave_client_outputs_unchanged(two_client_step):
    scheduler, step, output = two_client_step
    scheduler.make_stats.return_value = None
    result = update_ranking_from_output(scheduler, step, output)

    scheduler.make_stats.assert_called_once()
    assert set(result) == {1, 2}
    assert all(client.scheduler_stats is None for client in result.values())


def test_scheduler_stats_published_without_request_outputs():
    stats = Mock()
    scheduler = NS(
        requests={},
        finish_requests=Mock(),
        finished_req_ids_dict={},
        make_stats=Mock(return_value=stats),
    )
    result = update_ranking_from_output(
        scheduler, NS(num_scheduled_tokens={}), NS(prompt_logprobs_dict={})
    )

    scheduler.finish_requests.assert_not_called()
    assert set(result) == {0}
    assert isinstance(result[0], EngineCoreOutputs)
    assert result[0].outputs == []
    assert result[0].scheduler_stats is stats
    assert stats.iteration_records == []


@pytest.mark.parametrize("enabled", [True, False])
def test_scheduler_collects_perf_stats_only_when_enabled(two_client_step, enabled):
    scheduler, step, output = two_client_step
    metrics = scheduler.perf_metrics = Mock()
    metrics.is_enabled.return_value = enabled
    metrics.get_step_perf_stats_per_gpu.return_value = sentinel.perf_stats
    output.cudagraph_stats = sentinel.cudagraph_stats

    update_ranking_from_output(scheduler, step, output)

    metrics.is_enabled.assert_called_once_with()
    if enabled:
        metrics.get_step_perf_stats_per_gpu.assert_called_once_with(step)
    else:
        metrics.get_step_perf_stats_per_gpu.assert_not_called()
    scheduler.make_stats.assert_called_once_with(
        spec_decoding_stats=None,
        kv_connector_stats=None,
        cudagraph_stats=sentinel.cudagraph_stats,
        perf_stats=sentinel.perf_stats if enabled else None,
        ec_connector_stats=None,
    )


def test_missing_live_scores_rejected_before_finishing_any_request():
    reqs = {"a": _request("a", 0), "b": _request("b", 1)}
    scheduler = NS(requests=reqs, finish_requests=Mock(), finished_req_ids_dict={})
    with pytest.raises(ValueError, match="missing candidate values.*b"):
        update_ranking_from_output(
            scheduler,
            NS(num_scheduled_tokens={"a": 1, "b": 2}),
            NS(prompt_logprobs_dict={"a": object()}),
        )
    scheduler.finish_requests.assert_not_called()
    assert reqs["a"].num_in_flight_tokens == 3
    reqs["a"].take_prefill_stats.assert_not_called()


def test_unknown_and_finished_requests_are_ignored():
    done = _request("done", 0, finished=True)
    live = _request("live", 1)
    scheduler = NS(
        requests={"live": live, "done": done},
        finish_requests=Mock(return_value=[live]),
        finished_req_ids_dict={},
    )
    result = update_ranking_from_output(
        scheduler,
        NS(num_scheduled_tokens={"unknown": 1, "done": 2, "live": 3}),
        NS(prompt_logprobs_dict={"live": object()}),
    )
    scheduler.finish_requests.assert_called_once_with(["live"], RequestStatus.FINISHED_STOPPED)
    assert set(result) == {1}
    assert done.num_in_flight_tokens == 3
    done.take_prefill_stats.assert_not_called()
    done.take_events.assert_not_called()


class _NativeScheduler:
    def __init__(self, ranking=True):
        hf_config = NS(
            model_type="hstu" if ranking else "other",
            architectures=["HSTUForCausalLM" if ranking else "OtherForCausalLM"],
            embedding_config=Mock(return_value=NS(vocab_size=16)),
        )
        self.vllm_config = NS(model_config=NS(hf_config=hf_config))
        self.native_add = Mock()
        self.native_update = Mock()

    def add_request(self, request):
        return self.native_add(request)

    def update_from_output(self, scheduler_output, model_runner_output):
        return self.native_update(scheduler_output, model_runner_output)


class _Scheduler(RankingSchedulerMixin, _NativeScheduler):
    pass


def _ranking_request():
    return NS(
        prompt_token_ids=[1, 2, 7, 8],
        num_prompt_tokens=4,
        resumable=False,
        sampling_params=NS(
            max_tokens=1,
            prompt_logprobs=1,
            extra_args={"gr_params": {"uid": [15], "candidate_num": 2}},
        ),
    )


@pytest.mark.parametrize(
    ("prompt", "max_model_len"),
    [
        pytest.param([1, 2, 7, 8], None, id="missing-max-model-len"),
        pytest.param([1, 2, 7, 8], 16, id="below-limit"),
        pytest.param([1, 2, 7, 8], 4, id="at-limit"),
        pytest.param([15, 17, 7, 8], None, id="item-limit"),
    ],
)
def test_add_valid_ranking_request(prompt, max_model_len):
    scheduler = _Scheduler()
    if max_model_len is not None:
        scheduler.vllm_config.model_config.max_model_len = max_model_len
    request = _ranking_request()
    request.prompt_token_ids = prompt
    assert scheduler.add_request(request) is scheduler.native_add.return_value
    scheduler.native_add.assert_called_once_with(request)
    embedding = scheduler.vllm_config.model_config.hf_config.embedding_config
    embedding.assert_has_calls([call("user"), call("item")], any_order=True)


def test_prompt_exceeding_max_model_len_never_reaches_native_scheduler():
    scheduler = _Scheduler()
    scheduler.vllm_config.model_config.max_model_len = 3
    with pytest.raises(GRAdmissionError, match="max_model_len"):
        scheduler.add_request(_ranking_request())
    scheduler.native_add.assert_not_called()


def test_item_vocab_check_excludes_history_actions():
    scheduler = _Scheduler()
    request = _ranking_request()
    request.sampling_params.extra_args["gr_params"]["candidate_num"] = [2]
    request.prompt_token_ids = [1, 16, 0, 15]
    scheduler.add_request(request)
    scheduler.native_add.assert_called_once_with(request)


@pytest.mark.parametrize(
    ("field", "invalid", "message"),
    [
        ("extra_args", {}, "gr_params"),
        ("max_tokens", 2, "max_tokens"),
        ("prompt_logprobs", None, "prompt_logprobs"),
        ("prompt_logprob_token_ids", [[7], [8]], "prompt_logprob_token_ids"),
        ("prompt_logprob_start", 1, "prompt_logprob_start"),
        ("candidate_num", 0, "positive integer"),
        ("uid", [16], "outside the HSTU user table"),
        ("uid", [0, 15], "at most 1 UID"),
        ("prompt_token_ids", None, "requires prompt token IDs"),
        ("num_prompt_tokens", 5, "cover the entire prompt"),
        ("candidate_num", 6, "exceeds prompt token count"),
        ("candidate_num", 1, "even number"),
        ("prompt_token_ids", [16, 17, 7, 8], "History item ID 16 is outside"),
        ("prompt_token_ids", [-1, 17, 7, 8], "History item ID -1 is outside"),
        ("prompt_token_ids", [1, 2, 16, 8], "Candidate ID 16 is outside"),
        ("prompt_token_ids", [1, 2, 7, -1], "Candidate ID -1 is outside"),
        ("resumable", True, "resumable"),
    ],
)
def test_invalid_ranking_request_never_reaches_native_scheduler(field, invalid, message):
    scheduler = _Scheduler()
    request = _ranking_request()
    params = request.sampling_params
    if field in ("candidate_num", "uid"):
        params.extra_args["gr_params"][field] = invalid
    elif field in (
        "extra_args",
        "max_tokens",
        "prompt_logprobs",
        "prompt_logprob_token_ids",
        "prompt_logprob_start",
    ):
        setattr(params, field, invalid)
    else:
        setattr(request, field, invalid)
    with pytest.raises(GRAdmissionError, match=message):
        scheduler.add_request(request)
    scheduler.native_add.assert_not_called()


def test_add_request_checks_history_items_after_the_first_pair():
    scheduler = _Scheduler()
    request = _ranking_request()
    request.prompt_token_ids = [0, 17, 16, 18, 7, 8]
    request.num_prompt_tokens = len(request.prompt_token_ids)
    with pytest.raises(GRAdmissionError, match="History item ID 16 is outside"):
        scheduler.add_request(request)
    scheduler.native_add.assert_not_called()


def test_other_model_bypasses_ranking_validation():
    scheduler = _Scheduler(ranking=False)
    request = NS(sampling_params=None)
    scheduler.add_request(request)
    scheduler.native_add.assert_called_once_with(request)


@pytest.mark.parametrize(
    ("ranking", "scores", "use_ranking"),
    [
        (True, {"a": object()}, True),
        (True, {}, True),
        (True, None, False),
        (False, {"a": object()}, False),
        (False, None, False),
    ],
)
def test_update_routes_only_ranking_outputs(monkeypatch, ranking, scores, use_ranking):
    scheduler = _Scheduler(ranking)
    step = NS(num_scheduled_tokens={})
    output = NS(prompt_logprobs_dict=scores)
    ranking_update = Mock()
    monkeypatch.setattr(ranking_scheduler, "update_ranking_from_output", ranking_update)

    result = scheduler.update_from_output(step, output)

    if use_ranking:
        assert result is ranking_update.return_value
        ranking_update.assert_called_once_with(scheduler, step, output)
        scheduler.native_update.assert_not_called()
    else:
        assert result is scheduler.native_update.return_value
        scheduler.native_update.assert_called_once_with(step, output)
        ranking_update.assert_not_called()
