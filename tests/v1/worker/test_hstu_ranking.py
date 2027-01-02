# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# mypy: disable-error-code="attr-defined,no-untyped-def,no-any-return,misc,arg-type,var-annotated,union-attr,return-value,func-returns-value,no-untyped-call,operator,index,valid-type,no-redef,has-type,type-arg"
"""Dense ranking request validation, V2 batch collection, output and CUDA hooks."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, call, sentinel

import numpy as np
import pytest
import torch
from vllm.v1.outputs import LogprobsTensors, ModelRunnerOutput

from vllm_gr import patch, platforms
from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.v1.worker import ranking_common as common
from vllm_gr.v1.worker import ranking_v2 as ranking
from vllm_gr.v1.worker.cuda.v2 import ranking as hooks

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("value", [2, [2]])
def test_candidate_num(value):
    assert common.ranking_candidate_num({"candidate_num": value}) == 2


@pytest.mark.parametrize("bad", [None, True, "1", 1.0, 0, -1, [], [1, 2], [True]])
def test_invalid_candidate_num(bad):
    with pytest.raises(ValueError, match="candidate_num"):
        common.ranking_candidate_num({"candidate_num": bad})


def test_single_uid_bounds():
    assert common.ranking_uids({"uid": [0]}, user_vocab_size=8) == (0,)
    assert common.ranking_uids({"uid": [7]}, user_vocab_size=8) == (7,)
    assert common.ranking_uids({"uid": [8]}) == (8,)


@pytest.mark.parametrize("uids", [[7, 0], [0, 8]])
def test_reject_multiple_uids(uids):
    with pytest.raises(ValueError, match="at most 1 UID"):
        common.ranking_uids({"uid": uids}, user_vocab_size=8)


@pytest.mark.parametrize("bad", [None, 1, [], (1,), [True], [1.0], ["1"], [-1], [8]])
def test_invalid_uid(bad):
    with pytest.raises(ValueError, match="uid"):
        common.ranking_uids({"uid": bad}, user_vocab_size=8)


@pytest.mark.parametrize(
    "params",
    [NS(), NS(extra_args=[]), NS(extra_args={}), NS(extra_args={"gr_params": "invalid"})],
)
def test_request_requires_gr_params(params):
    with pytest.raises(ValueError, match="gr_params"):
        common.ranking_request_params(params)


def test_valid_sampling_params():
    params = {"candidate_num": 2, "uid": [1]}
    sampling = NS(extra_args={"gr_params": params}, max_tokens=1, prompt_logprobs=1)
    assert common.ranking_request_params(sampling) == params
    common.validate_ranking_sampling_params(sampling)


@pytest.mark.parametrize("start", [None, 0])
def test_ranking_accepts_default_prompt_scoring(start):
    sampling = NS(
        max_tokens=1, prompt_logprobs=1, prompt_logprob_token_ids=None, prompt_logprob_start=start
    )
    common.validate_ranking_sampling_params(sampling)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prompt_logprob_token_ids", [[7], [8]]),
        ("prompt_logprob_token_ids", []),
        ("prompt_logprob_start", 1),
    ],
)
def test_ranking_rejects_unsupported_prompt_scoring(field, value):
    sampling = NS(max_tokens=1, prompt_logprobs=1, **{field: value})
    with pytest.raises(ValueError, match=field):
        common.validate_ranking_sampling_params(sampling)


@pytest.mark.parametrize(
    ("max_tokens", "prompt_logprobs", "message"),
    [
        (None, 1, "max_tokens"),
        (2, 1, "max_tokens"),
        (1, 0, "prompt_logprobs"),
        (1, 2, "prompt_logprobs"),
    ],
)
def test_invalid_sampling_params(max_tokens, prompt_logprobs, message):
    with pytest.raises(ValueError, match=message):
        common.validate_ranking_sampling_params(
            NS(max_tokens=max_tokens, prompt_logprobs=prompt_logprobs)
        )


def test_user_vocab_size_uses_user_embedding():
    embedding = Mock(return_value=NS(vocab_size=73))
    config = NS(model_config=NS(hf_config=NS(embedding_config=embedding)))
    assert common.ranking_user_vocab_size(config) == 73
    embedding.assert_called_once_with("user")


def test_user_vocab_size_requires_embedding_config():
    with pytest.raises(ValueError, match="HSTU model configuration"):
        common.ranking_user_vocab_size(NS(model_config=NS(hf_config=NS())))


def _assert_candidates(values, ids, scores):
    assert isinstance(values, LogprobsTensors)
    torch.testing.assert_close(values.logprob_token_ids, torch.tensor(ids, dtype=torch.int32))
    torch.testing.assert_close(values.logprobs, torch.tensor(scores, dtype=torch.float32))
    torch.testing.assert_close(
        values.selected_token_ranks, torch.zeros(len(ids), dtype=torch.int32)
    )


def test_build_candidate_ranking_output():
    ids = torch.tensor([[42], [23]], dtype=torch.int64)
    scores = torch.tensor([[0.5], [-1.25]], dtype=torch.float16)
    _assert_candidates(
        common.build_candidate_ranking_output(ids, scores),
        [[42, 42], [23, 23]],
        [[0.5, 0.5], [-1.25, -1.25]],
    )
    with pytest.raises(ValueError, match="same row count"):
        common.build_candidate_ranking_output(ids, scores[:1])


def test_frontend_prompt_logprobs_stride_preserves_one_candidate_per_row():
    values = common.build_candidate_ranking_output(torch.tensor([7, 8]), torch.tensor([4.0, 5.0]))
    # prompt_logprobs=1 decodes the selected token and the top-1 token in each row.
    ids = values.logprob_token_ids.tolist()
    scores = values.logprobs.tolist()
    assert all(len(row) == 2 for row in ids + scores)
    rows = [
        dict(zip(row_ids, row_scores, strict=True))
        for row_ids, row_scores in zip(ids, scores, strict=True)
    ]
    assert rows == [{7: 4.0}, {8: 5.0}]


def test_prompt_logprobs_to_cpu_preserves_missing_values():
    def device_tensor(cpu_value):
        return NS(cpu=Mock(return_value=cpu_value))

    values = LogprobsTensors(
        logprob_token_ids=device_tensor(torch.tensor([[7, 7]], dtype=torch.int32)),
        logprobs=device_tensor(torch.tensor([[0.5, 0.5]])),
        selected_token_ranks=device_tensor(torch.tensor([0], dtype=torch.int32)),
    )
    copied = common.prompt_logprobs_to_cpu({"a": values, "b": None})
    assert copied["b"] is None
    _assert_candidates(copied["a"], [[7, 7]], [[0.5, 0.5]])


def test_assemble_ranking_output():
    scores = {"a": object(), "b": None}
    output = common.assemble_ranking_output(["b", "a"], scores)
    assert isinstance(output, ModelRunnerOutput)
    assert output.req_ids == ["b", "a"]
    assert output.sampled_token_ids is None
    assert output.prompt_logprobs_dict == scores
    assert output.kv_connector_output is None


@pytest.fixture
def runner():
    model = NS(hf_config=HSTUConfig(architectures=["HSTUForCausalLM"]))
    return NS(
        vllm_config=NS(model_config=model, scheduler_config=NS(async_scheduling=False)),
        execute_model_state=None,
        model_state=None,
    )


def _request(key, uid, count):
    params = {"uid": uid, "candidate_num": count}
    return NS(req_id=key, sampling_params=NS(extra_args={"gr_params": params}))


def _step():
    return NS(
        scheduled_new_reqs=[_request("b", [12], 1), _request("a", [9], [2])],
        finished_req_ids=set(),
    )


@pytest.fixture
def batch():
    return NS(
        req_ids=["a", "b"],
        query_start_loc_np=np.array([0, 6, 9], dtype=np.int32),
        input_ids=torch.tensor([1, 11, 2, 13, 7, 8, 3, 10, 4, 99]),
    )


@pytest.mark.parametrize("tensor_offsets", [False, True], ids=["numpy", "tensor"])
def test_batch_uses_request_order_and_candidate_suffixes(runner, batch, tensor_offsets):
    if tensor_offsets:
        del batch.query_start_loc_np
        batch.query_start_loc = torch.tensor([0, 6, 9, 9])
    ranking.record_ranking_requests_v2(runner, _step())
    collected = ranking.collect_ranking_batch_v2(runner, batch)
    assert collected.candidate_num == (2, 1)
    assert collected.uids == (9, 12)
    assert collected.candidate_ranges == ((4, 6), (8, 9))


def test_retiring_one_request_preserves_the_other(runner):
    ranking.record_ranking_requests_v2(runner, _step())
    ranking.forget_ranking_requests_v2(runner, {"a", "unknown"})
    assert ranking.collect_ranking_batch_v2(runner, NS(req_ids=["a"])) is None
    remaining = NS(req_ids=["b"], query_start_loc_np=np.array([0, 3], dtype=np.int32))
    assert ranking.collect_ranking_batch_v2(runner, remaining) == common.RankingBatch(
        (1,), (12,), ((2, 3),)
    )


def test_request_reuse_and_retirement(runner, batch):
    assert ranking.collect_ranking_batch_v2(runner, batch) is None
    ranking.record_ranking_requests_v2(runner, _step())
    replacement = NS(req_id="b", sampling_params=NS(extra_args={}))
    ranking.record_ranking_requests_v2(runner, NS(scheduled_new_reqs=[replacement]))
    with pytest.raises(ValueError, match="cannot mix"):
        ranking.collect_ranking_batch_v2(runner, batch)
    ranking.forget_ranking_requests_v2(runner, {"a", "unknown"})
    assert ranking.collect_ranking_batch_v2(runner, batch) is None


@pytest.mark.parametrize(
    ("uid", "count", "message"),
    [([12], 4, "exceeds scheduled tokens"), ([9, 12], 1, "at most 1 UID")],
)
def test_reject_invalid_second_request(runner, batch, uid, count, message):
    step = NS(scheduled_new_reqs=[_request("a", [9], 2), _request("b", uid, count)])
    ranking.record_ranking_requests_v2(runner, step)
    with pytest.raises(ValueError, match=message):
        ranking.collect_ranking_batch_v2(runner, batch)


def test_batch_requires_offsets(runner, batch):
    ranking.record_ranking_requests_v2(runner, _step())
    del batch.query_start_loc_np
    with pytest.raises(ValueError, match="query_start_loc"):
        ranking.collect_ranking_batch_v2(runner, batch)


def test_model_inputs_bridge_rebuilds_batch_without_double_wrapping(runner, batch):
    ranking.install_ranking_model_inputs_bridge(runner)
    assert runner.model_state is None

    def prepare_inputs(input_batch, req_states):
        return {"input_ids": input_batch.input_ids, "states": req_states}

    runner.model_state = NS(prepare_inputs=prepare_inputs)
    ranking.install_ranking_model_inputs_bridge(runner)
    prepare = runner.model_state.prepare_inputs
    ranking.install_ranking_model_inputs_bridge(runner)
    assert runner.model_state.prepare_inputs is prepare
    assert prepare(batch, sentinel.states)["ranking_batch"] is None

    ranking.record_ranking_requests_v2(runner, _step())
    inputs = prepare(batch, sentinel.states)
    assert inputs["input_ids"] is batch.input_ids
    assert inputs["states"] is sentinel.states
    assert inputs["ranking_batch"] == common.RankingBatch((2, 1), (9, 12), ((4, 6), (8, 9)))


@pytest.fixture
def active_runner(runner, batch):
    ranking.record_ranking_requests_v2(runner, _step())
    runner.execute_model_state = NS(
        input_batch=batch, hidden_states=torch.arange(10, dtype=torch.float16)[:, None]
    )
    return runner


def test_non_ranking_output_leaves_native_state_intact(active_runner):
    active_runner.vllm_config.model_config.hf_config = NS(model_type="other")
    state = active_runner.execute_model_state
    assert ranking.maybe_return_ranking_output_v2(active_runner) is None
    assert active_runner.execute_model_state is state


def test_ranking_without_execute_state_returns_none(runner):
    assert ranking.maybe_return_ranking_output_v2(runner) is None


def _native(runner, arg, *args, **kwargs):
    return runner.native(arg, *args, **kwargs)


def test_warmup_consumes_state_without_native_sampling(runner, batch):
    runner.native = Mock()
    runner.execute_model_state = NS(input_batch=batch, hidden_states=torch.zeros(9, 1))
    sample = hooks.make_patched_sample_tokens(_native)
    output = sample(runner, None)
    assert isinstance(output, ModelRunnerOutput)
    assert output.req_ids == ["a", "b"]
    assert output.prompt_logprobs_dict == {}
    assert output.sampled_token_ids is None
    assert runner.execute_model_state is None
    runner.native.assert_not_called()


def _assert_batch_scores(output):
    assert output.req_ids == ["a", "b"]
    assert output.sampled_token_ids is None
    assert output.kv_connector_output is None
    assert set(output.prompt_logprobs_dict) == {"a", "b"}
    _assert_candidates(output.prompt_logprobs_dict["a"], [[7, 7], [8, 8]], [[4.0, 4.0], [5.0, 5.0]])
    _assert_candidates(output.prompt_logprobs_dict["b"], [[4, 4]], [[8.0, 8.0]])


@pytest.mark.parametrize("host_ids", [False, True], ids=["input_ids", "token_ids"])
def test_sync_output_slices_candidates_and_clears_state(
    active_runner, batch, monkeypatch, host_ids
):
    if host_ids:
        batch.token_ids = tuple(batch.input_ids.tolist())
        del batch.input_ids
    to_cpu = Mock(wraps=common.prompt_logprobs_to_cpu)
    monkeypatch.setattr(common, "prompt_logprobs_to_cpu", to_cpu)
    factory = Mock()
    output = ranking.maybe_return_ranking_output_v2(active_runner, async_output_factory=factory)
    _assert_batch_scores(output)
    to_cpu.assert_called_once()
    factory.assert_not_called()
    assert active_runner.execute_model_state is None


def test_async_output_delegates_candidate_transfer(active_runner):
    active_runner.vllm_config.scheduler_config.async_scheduling = True
    factory = Mock(return_value=sentinel.async_output)
    result = ranking.maybe_return_ranking_output_v2(active_runner, async_output_factory=factory)
    assert result is sentinel.async_output
    factory.assert_called_once()
    owner, output, scores = factory.call_args.args
    assert owner is active_runner
    assert scores is output.prompt_logprobs_dict
    _assert_batch_scores(output)
    assert active_runner.execute_model_state is None


def test_async_output_requires_platform_factory(active_runner):
    active_runner.vllm_config.scheduler_config.async_scheduling = True
    with pytest.raises(RuntimeError, match="does not support async HSTU ranking output"):
        ranking.maybe_return_ranking_output_v2(active_runner)


def test_output_requires_tensor(active_runner):
    active_runner.execute_model_state.hidden_states = [1, 2]
    with pytest.raises(TypeError, match="tensor"):
        ranking.maybe_return_ranking_output_v2(active_runner)


def test_output_rejects_mismatched_request_count(active_runner, monkeypatch):
    one_request = common.RankingBatch((2,), (9,), ((4, 6),))
    monkeypatch.setattr(ranking, "collect_ranking_batch_v2", Mock(return_value=one_request))
    with pytest.raises(ValueError, match="input request count"):
        ranking.maybe_return_ranking_output_v2(active_runner)


def test_engine_core_environment_failure_prevents_ranking_hooks(monkeypatch):
    integration = Mock(spec=["check_environment", "install_ranking_attention_hooks"])
    error = RuntimeError("unsupported runtime")
    integration.check_environment.side_effect = error
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda: integration)

    with pytest.raises(RuntimeError) as exc:
        patch._install_ranking_v2_hooks()
    assert exc.value is error
    integration.check_environment.assert_called_once_with()
    integration.install_ranking_attention_hooks.assert_not_called()


def test_engine_core_checks_environment_before_installing_ranking_hooks(monkeypatch):
    integration = Mock(spec=["check_environment", "install_ranking_attention_hooks"])
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda: integration)

    patch._install_ranking_v2_hooks()
    assert integration.method_calls == [
        call.check_environment(),
        call.install_ranking_attention_hooks(),
    ]


@pytest.mark.parametrize(
    "factory",
    [
        hooks.make_patched_execute_model,
        hooks.make_patched_add_requests,
        hooks.make_patched_sample_tokens,
    ],
)
def test_cuda_hooks_are_idempotent_and_preserve_native_calls(factory, runner, monkeypatch):
    runner.vllm_config.model_config.hf_config = NS(model_type="other")
    runner.native = Mock()
    for name in (
        "install_ranking_model_inputs_bridge",
        "record_ranking_requests_v2",
        "forget_ranking_requests_v2",
    ):
        monkeypatch.setattr(ranking, name, Mock(side_effect=AssertionError(name)))
    patched = factory(_native)
    assert factory(patched) is patched
    step = _step()
    assert patched(runner, step) is runner.native.return_value
    runner.native.assert_called_once_with(step)


def test_cuda_dummy_sampler_skips_only_ranking_models(runner):
    runner.native = Mock()
    hidden_states = torch.zeros(9, 1)
    dummy_sampler = hooks.make_patched_dummy_sampler_run(_native)
    assert hooks.make_patched_dummy_sampler_run(dummy_sampler) is dummy_sampler
    assert dummy_sampler(runner, hidden_states) is None
    runner.native.assert_not_called()

    runner.vllm_config.model_config.hf_config = NS(model_type="other")
    assert dummy_sampler(runner, hidden_states) is runner.native.return_value
    runner.native.assert_called_once_with(hidden_states)


def test_cuda_execute_prepares_inputs_and_forgets_finished_before_native(runner, monkeypatch):
    step = NS(finished_req_ids={"a"})
    calls = []

    def native(owner, scheduler_output, **kwargs):
        calls.append(("execute", owner, scheduler_output, kwargs))
        return sentinel.executed

    monkeypatch.setattr(
        ranking,
        "install_ranking_model_inputs_bridge",
        lambda owner: calls.append(("bridge", owner)),
    )
    monkeypatch.setattr(
        ranking,
        "forget_ranking_requests_v2",
        lambda owner, ids: calls.append(("forget", owner, ids)),
    )
    execute = hooks.make_patched_execute_model(native)
    assert execute(runner, step, flag=True) is sentinel.executed
    assert calls == [
        ("bridge", runner),
        ("forget", runner, {"a"}),
        ("execute", runner, step, {"flag": True}),
    ]


@pytest.mark.parametrize("is_ranking", [True, False])
def test_cuda_add_requests_records_only_for_ranking_models(runner, monkeypatch, is_ranking):
    if not is_ranking:
        runner.vllm_config.model_config.hf_config = NS(model_type="other")
    step = _step()
    record = Mock()
    monkeypatch.setattr(ranking, "record_ranking_requests_v2", record)
    native = Mock(spec=[])  # Prevent Mock from fabricating the hook marker.
    add = hooks.make_patched_add_requests(native)

    assert add(runner, step) is native.return_value
    native.assert_called_once_with(runner, step)
    if is_ranking:
        record.assert_called_once_with(runner, step)
    else:
        record.assert_not_called()


def test_cuda_add_requests_registers_batch_and_calls_native(runner, batch):
    runner.native = Mock()
    step = _step()
    add = hooks.make_patched_add_requests(_native)
    assert add(runner, step) is runner.native.return_value
    runner.native.assert_called_once_with(step)
    assert ranking.collect_ranking_batch_v2(runner, batch).uids == (9, 12)


def test_cuda_sample_uses_ranking_result_then_falls_back_without_state(active_runner):
    active_runner.native = Mock()
    sample = hooks.make_patched_sample_tokens(_native)
    _assert_batch_scores(sample(active_runner, None))
    active_runner.native.assert_not_called()
    assert sample(active_runner, sentinel.grammar) is active_runner.native.return_value
    active_runner.native.assert_called_once_with(sentinel.grammar)
