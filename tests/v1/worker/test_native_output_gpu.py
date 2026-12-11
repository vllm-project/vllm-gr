# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native result lifetime at the CUDA stage's asynchronous output boundary."""

from contextlib import nullcontext
from threading import Condition
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.v1.beam.dispatch import (
    GR_WORKER_RESULT_ATTR,
    GRDeviceStateRef,
    GRWorkerResult,
)
from vllm_gr.v1.metrics.gpu import GPUStageMetrics
from vllm_gr.v1.worker.cuda import gpu_beam_stage_runner as stages
from vllm_gr.v1.worker.cuda.gpu_stage_hooks import CudaStageHooksType
from vllm_gr.v1.worker.cuda.v1.gpu_beam_stage_runner_v1 import CudaStageHooksV1
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_metric_harvest_preserves_receipt_and_control_slot_order() -> None:
    receipt = GRWorkerResult(
        session_id="session",
        dispatch_id=0,
        stage_index=0,
        produced_token_count=1,
        device_state=GRDeviceStateRef("session", 0),
        finished=False,
    )
    output = stages.ModelRunnerOutput(req_ids=[], sampled_token_ids=[])
    setattr(output, GR_WORKER_RESULT_ATTR, {"session": receipt})
    owner = SimpleNamespace(
        copy_done=[Mock()],
        host_control=torch.tensor([[[1, 0, 0]]]),
        control_drained=Condition(),
        control_busy=[True],
        release_terminal_if_drained=Mock(return_value=False),
    )

    def harvest(slot: int) -> dict[str, Any]:
        assert slot == 0 and owner.control_busy[slot]
        owner.copy_done[slot].synchronize.assert_called_once()
        return {"sampled": True, "timings": {"forward": 0.004}, "effective_widths": [4]}

    owner.metrics = SimpleNamespace(
        enabled=True, slots=[{"sampled": True}], consume=Mock(side_effect=harvest)
    )
    execution = SimpleNamespace(
        entries=(SimpleNamespace(metadata=SimpleNamespace(is_last_stage=False)),)
    )
    pending = stages.AsyncGPUBeamOutput(owner, execution, 0, False)
    pending._convert = Mock(return_value=output)
    assert pending.get_output() is output
    measured = getattr(output, GR_WORKER_RESULT_ATTR)["session"]
    assert measured.device_state == receipt.device_state
    assert measured.terminal_result is receipt.terminal_result
    assert measured.produced_token_count == receipt.produced_token_count
    assert measured.metrics["timings"]["forward"] == 0.004
    assert output.sampled_token_ids == []
    assert not owner.control_busy[0]
    assert pending.get_output() is output
    owner.metrics.consume.assert_called_once_with(0)


@pytest.mark.parametrize(  # type: ignore[misc]
    "error_type", [RuntimeError, ValueError, TypeError, IndexError, None]
)
@pytest.mark.parametrize("terminal_payload", [False, True])  # type: ignore[misc]
def test_metric_harvest_failure_preserves_result_and_terminal_cleanup(
    error_type: type[Exception] | None, terminal_payload: bool
) -> None:
    terminal = object()
    receipt = GRWorkerResult(
        session_id="session",
        dispatch_id=0,
        stage_index=0,
        produced_token_count=1,
        device_state=GRDeviceStateRef("session", 0),
        finished=True,
        terminal_result=terminal,
    )
    output = stages.ModelRunnerOutput(req_ids=[], sampled_token_ids=[])
    setattr(output, GR_WORKER_RESULT_ATTR, {"session": receipt})
    owner = SimpleNamespace(
        binding=SimpleNamespace(session_id="session"),
        copy_done=[Mock()],
        host_control=torch.tensor([[[1, 1, 0]]]),
        final_output=SimpleNamespace(wait_embedded_control=Mock(return_value=[1, 1, 0])),
        control_drained=Condition(),
        control_busy=[True],
        request_terminal_release=Mock(),
        release_terminal_if_drained=Mock(return_value=True),
        metrics=SimpleNamespace(
            enabled=True,
            slots=[{"sampled": True}],
            consume=(
                Mock(side_effect=error_type("timing read failed"))
                if error_type is not None
                else Mock(return_value={"bad_payload": object()})
            ),
        ),
    )
    execution = SimpleNamespace(
        entries=(SimpleNamespace(metadata=SimpleNamespace(is_last_stage=True)),)
    )
    pending = stages.AsyncGPUBeamOutput(owner, execution, 0, terminal_payload)
    pending._convert = Mock(return_value=output)
    pending._conversion_failure = Mock(side_effect=AssertionError("native result was replaced"))

    def release() -> bool:
        assert not owner.control_busy[0]
        owner.request_terminal_release.assert_called_once_with()
        return True

    owner.release_terminal_if_drained.side_effect = release
    assert pending.get_output() is output
    returned = getattr(output, GR_WORKER_RESULT_ATTR)["session"]
    assert returned.terminal_result is terminal
    assert returned.produced_token_count == 1
    assert returned.device_state == receipt.device_state
    assert returned.finished and returned.resources_released
    assert returned.metrics is None
    assert pending.get_output() is output
    owner.metrics.consume.assert_called_once_with(0)
    owner.release_terminal_if_drained.assert_called_once_with()


@pytest.mark.parametrize("failure_at", ["control_d2h", "terminal_d2h", "conversion"])  # type: ignore[misc]
def test_native_output_failure_still_propagates(failure_at: str) -> None:
    error = RuntimeError("native CUDA or D2H failure")
    owner = SimpleNamespace(
        copy_done=[Mock()],
        host_control=torch.tensor([[[1, 1, 0]]]),
        final_output=SimpleNamespace(wait_embedded_control=Mock()),
        control_drained=Condition(),
        control_busy=[True],
        request_terminal_release=Mock(),
        release_terminal_if_drained=Mock(),
        metrics=SimpleNamespace(enabled=False, consume=Mock()),
    )
    execution = SimpleNamespace(
        entries=(SimpleNamespace(metadata=SimpleNamespace(is_last_stage=True)),)
    )
    pending = stages.AsyncGPUBeamOutput(owner, execution, 0, failure_at == "terminal_d2h")
    if failure_at == "control_d2h":
        owner.copy_done[0].synchronize.side_effect = error
    elif failure_at == "terminal_d2h":
        owner.final_output.wait_embedded_control.side_effect = error
    else:
        pending._convert = Mock(side_effect=error)
    with pytest.raises(RuntimeError) as caught:
        pending.get_output()
    assert caught.value is error
    assert not owner.control_busy[0]
    assert pending._output is None
    owner.metrics.consume.assert_not_called()
    owner.request_terminal_release.assert_not_called()
    owner.release_terminal_if_drained.assert_not_called()


@pytest.mark.parametrize("hooks_type", [CudaStageHooksV1, CudaStageHooksV2])  # type: ignore[misc]
@pytest.mark.parametrize("has_native_output", [False, True])  # type: ignore[misc]
def test_finish_native_output_preserves_resources_and_bookkeeping(
    hooks_type: CudaStageHooksType, has_native_output: bool
) -> None:
    resources = {
        "_gr_v2_runtime": object(),
        "_beam_decode_graph": object(),
        "_gr_gpu_stage_runner_cache": {1: object()},
        "_beam_sessions": {"request": object()},
        "postprocess_num_computed_tokens": Mock(side_effect=AssertionError("counter update")),
        "_update_states": Mock(side_effect=AssertionError("native bookkeeping")),
    }
    worker = SimpleNamespace(**resources)
    expected = {**resources, "execute_model_state": None}
    if has_native_output:
        worker.execute_model_state = object()
        worker.kv_connector_output = object()
        expected["kv_connector_output"] = worker.kv_connector_output
    if hooks_type is CudaStageHooksV1:
        expected["kv_connector_output"] = None
    hooks = hooks_type(worker)
    for _ in range(2):
        hooks.finish_native_output()
        assert vars(worker) == expected


def test_v1_prefill_retains_native_state_until_output_completion() -> None:
    logits = torch.zeros((1, 4))
    state = SimpleNamespace(logits=logits)
    connector = object()
    worker = SimpleNamespace(execute_model_state=state, kv_connector_output=connector)
    hooks = CudaStageHooksV1(worker)
    assert hooks.prefill_logits(Mock(return_value=None), object()) is logits
    assert worker.execute_model_state is state
    assert worker.kv_connector_output is connector
    hooks.finish_native_output()
    assert worker.execute_model_state is None
    assert worker.kv_connector_output is None


@pytest.fixture(params=[CudaStageHooksV1, CudaStageHooksV2], ids=["v1", "v2"])  # type: ignore[misc]
def sample_owner(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    # A cancelled successor dispatch still publishes a control receipt.
    # CPU tensors and fake events isolate ordering; device tests cover real DMA.
    worker = SimpleNamespace(execute_model_state=object(), kv_connector_output=object())
    execution = SimpleNamespace(
        entries=(
            SimpleNamespace(metadata=SimpleNamespace(produces_output=True, is_last_stage=False)),
        )
    )
    owner = SimpleNamespace(
        worker=worker,
        hooks=request.param(worker),
        execution_error=None,
        pending=(execution, 0),
        cancelled=True,
        hidden=None,
        logits=None,
        bindings=(object(),),
        beam=SimpleNamespace(
            state=SimpleNamespace(
                device=torch.device("cpu"),
                num_generated_tokens=torch.ones(1, dtype=torch.int32),
                is_finished=torch.ones(1, dtype=torch.bool),
                error_code=torch.zeros(1, dtype=torch.int32),
            )
        ),
        device_control=torch.tensor([[[1, 0, 0]]], dtype=torch.int32),
        host_control=torch.empty((1, 1, 3), dtype=torch.int32),
        produced_ready=[Mock()],
        last_work=Mock(),
        copy_stream=Mock(),
        copy_done=[Mock()],
    )
    owner.metrics = GPUStageMetrics(owner, 1)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock(return_value=object()))
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(
        owner.hooks, "finish_native_output", Mock(wraps=owner.hooks.finish_native_output)
    )
    return owner


def test_sample_finishes_native_output_after_enqueue_before_clearing_pending(
    sample_owner: Any,
) -> None:
    owner = sample_owner
    pending = owner.pending
    native_state, connector = owner.worker.execute_model_state, owner.worker.kv_connector_output
    finish = owner.hooks.finish_native_output

    def observe_finish() -> None:
        owner.produced_ready[0].record.assert_called_once()
        owner.last_work.record.assert_called_once()
        owner.copy_done[0].record.assert_called_once_with(owner.copy_stream)
        assert owner.pending is pending
        assert owner.worker.execute_model_state is native_state
        assert owner.worker.kv_connector_output is connector

    finish.side_effect = observe_finish
    receipt = stages.GPUBeamStageRunner.sample(owner)
    finish.assert_called_once_with()
    assert receipt.execution is pending[0] and receipt.slot == pending[1]
    assert owner.pending is None
    assert owner.host_control.tolist() == [[[0, 1, 0]]]
    # A replacement hook owns the native field policy; the core must not also
    # write the fields after the hook returns.
    assert owner.worker.execute_model_state is native_state
    assert owner.worker.kv_connector_output is connector


@pytest.mark.parametrize("hook", ["stop", "enqueue_copy"])  # type: ignore[misc]
def test_metrics_hook_failure_does_not_block_native_output(sample_owner: Any, hook: str) -> None:
    owner = sample_owner
    recorder = Mock(side_effect=RuntimeError("telemetry hook failed"))
    setattr(owner.metrics, hook, recorder)
    receipt = stages.GPUBeamStageRunner.sample(owner)
    assert recorder.called
    assert receipt.slot == 0 and owner.pending is None
    owner.copy_done[0].record.assert_called_once_with(owner.copy_stream)
    owner.hooks.finish_native_output.assert_called_once_with()


def test_metrics_initialization_failure_keeps_cuda_hooks_optional(
    sample_owner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.metrics import gpu

    owner = sample_owner
    constructor = Mock(side_effect=RuntimeError("telemetry initialization failed"))
    monkeypatch.setattr(gpu, "GPUStageMetrics", constructor)
    owner.metrics = stages.GPUBeamStageRunner._init_metrics(owner)
    owner.beam.runners = (SimpleNamespace(),)
    stages.GPUBeamStageRunner._bind_metrics(owner)
    assert owner.beam.runners[0]._gr_metrics is None
    assert stages.GPUBeamStageRunner.sample(owner).slot == 0
    constructor.assert_called_once()
    owner.hooks.finish_native_output.assert_called_once_with()


def test_metrics_copy_failure_does_not_block_native_output(sample_owner: Any) -> None:
    owner = sample_owner
    copy = Mock(side_effect=RuntimeError("telemetry copy failed"))
    owner.metrics.enabled = True
    owner.metrics.slots = [
        {"sampled": True, "width": 1, "host": SimpleNamespace(copy_=copy), "device": object()}
    ]

    receipt = stages.GPUBeamStageRunner.sample(owner)

    copy.assert_called_once()
    assert not owner.metrics.enabled
    assert receipt.slot == 0 and owner.pending is None
    assert owner.host_control.tolist() == [[[0, 1, 0]]]
    owner.copy_done[0].record.assert_called_once_with(owner.copy_stream)
    owner.hooks.finish_native_output.assert_called_once_with()


@pytest.mark.parametrize(  # type: ignore[misc]
    "failure_at", ["execute", "grammar", "pending", "logits", "enqueue", "terminal_enqueue"]
)
def test_failed_sample_preserves_native_output(sample_owner: Any, failure_at: str) -> None:
    owner = sample_owner
    error = RuntimeError("injected failure")
    grammar = None
    if failure_at == "execute":
        owner.execution_error = error
    elif failure_at == "grammar":
        grammar = object()
    elif failure_at == "pending":
        owner.pending = None
    elif failure_at == "logits":
        owner.cancelled = False
    elif failure_at == "terminal_enqueue":
        owner.pending[0].entries[0].metadata.is_last_stage = True
        owner.final_output = SimpleNamespace(enqueue=Mock(side_effect=error))
    else:
        owner.copy_done[0].record.side_effect = error
    pending = owner.pending
    native_state, connector = owner.worker.execute_model_state, owner.worker.kv_connector_output
    with pytest.raises(RuntimeError) as failure:
        stages.GPUBeamStageRunner.sample(owner, grammar)
    if failure_at == "execute":
        assert failure.value.__cause__ is error
    elif failure_at in ("enqueue", "terminal_enqueue"):
        assert failure.value is error
    owner.hooks.finish_native_output.assert_not_called()
    assert owner.pending is pending
    assert owner.worker.execute_model_state is native_state
    assert owner.worker.kv_connector_output is connector


def test_execute_failure_is_propagated_to_sampling(
    sample_owner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.v1.core.sched.output import SchedulerOutput

    owner = sample_owner
    owner.worker.device = "cuda"
    error = RuntimeError("native execution failed")
    owner.execute = Mock(side_effect=error)
    monkeypatch.setattr(stages, "get_stage_runner", Mock(return_value=owner))
    pending = owner.pending
    native_state = owner.worker.execute_model_state
    with pytest.raises(RuntimeError) as execute_failure:
        stages.execute_cuda_stage(
            owner.worker, SchedulerOutput.make_empty(), Mock(), hooks_type=type(owner.hooks)
        )
    assert execute_failure.value is error
    with pytest.raises(RuntimeError, match="execute_model failed") as sample_failure:
        stages.GPUBeamStageRunner.sample(owner)
    assert sample_failure.value.__cause__ is error
    owner.hooks.finish_native_output.assert_not_called()
    assert owner.pending is pending
    assert owner.worker.execute_model_state is native_state


def test_native_output_finish_failure_propagates_without_publishing_receipt(
    sample_owner: Any,
) -> None:
    owner = sample_owner
    pending = owner.pending
    error = RuntimeError("native output cleanup failed")
    owner.hooks.finish_native_output.side_effect = error
    native_state, connector = owner.worker.execute_model_state, owner.worker.kv_connector_output
    with pytest.raises(RuntimeError) as failure:
        stages.GPUBeamStageRunner.sample(owner)
    assert failure.value is error
    owner.copy_done[0].record.assert_called_once_with(owner.copy_stream)
    owner.hooks.finish_native_output.assert_called_once_with()
    assert owner.pending is pending
    assert owner.worker.execute_model_state is native_state
    assert owner.worker.kv_connector_output is connector
