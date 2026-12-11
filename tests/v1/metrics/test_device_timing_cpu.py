# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""NPU receipt lookahead, event reuse and telemetry failure isolation."""

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from prometheus_client import CollectorRegistry

from vllm_gr.v1.metrics import telemetry
from vllm_gr.v1.metrics.npu import NPUStageMetrics
from vllm_gr.v1.metrics.prometheus import PrometheusMetricsCollector

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.fixture  # type: ignore[misc]
def events(monkeypatch: pytest.MonkeyPatch) -> Any:
    state = SimpleNamespace(now=0.0, complete=False, allocations=0, failure=None)

    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing
            state.allocations += 1

        def record(self) -> None:
            if state.failure == "record":
                raise RuntimeError("event record failure")
            self.stamp = state.now

        def query(self) -> bool:
            if state.failure == "query":
                raise RuntimeError("event query failure")
            return bool(state.complete)

        def elapsed_time(self, other: Any) -> float:
            assert state.complete, "elapsed time must follow the existing D2H"
            if state.failure == "elapsed":
                raise RuntimeError("event elapsed failure")
            return float((other.stamp - self.stamp) * 1000)

    module = ModuleType("torch_npu")
    module.__spec__ = ModuleSpec("torch_npu", loader=None)
    module.npu = SimpleNamespace(Event=Event)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_npu", module)
    telemetry.metrics_config.cache_clear()
    yield state
    telemetry.metrics_config.cache_clear()


def metadata(index: int, *, generation: int = 1) -> Any:
    return SimpleNamespace(
        stage_index=index, owner_generation=generation, beam_params=SimpleNamespace(max_tokens=3)
    )


def test_intermediate_receipts_do_not_read_events_and_terminal_keeps_sid(events: Any) -> None:
    metrics = NPUStageMetrics("npu")
    for index, seconds in enumerate((0.010, 0.020, 0.030)):
        metrics.begin(metadata(index))
        events.now += seconds
        metrics.stop("forward")
        metrics.start("constraint_select")
        events.now += 0.001
        metrics.stop("constraint_select")
        metrics.finish_stage()
        if index < 2:
            assert len(metrics.stages) == index + 1
    events.complete = True  # The existing terminal packed D2H finishes.
    result = metrics.consume()
    assert result is not None
    assert [stage["sid_level"] for stage in result["stages"]] == [1, 2, 3]
    assert [stage["stage_seconds"] for stage in result["stages"]] == pytest.approx(
        [0.011, 0.021, 0.031]
    )
    allocations = events.allocations
    metrics.begin(metadata(0, generation=2))
    assert events.allocations == allocations
    assert len(metrics.stages) == 1


def test_disabled_and_unsampled_allocate_no_npu_events(
    events: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_GR_METRICS_ENABLED", "0")
    telemetry.metrics_config.cache_clear()
    disabled = NPUStageMetrics("npu")
    disabled.begin(metadata(0))
    assert disabled.consume() is None and events.allocations == 0
    monkeypatch.setenv("VLLM_GR_METRICS_ENABLED", "1")
    monkeypatch.setenv("VLLM_GR_METRICS_SAMPLE_EVERY", "2")
    telemetry.metrics_config.cache_clear()
    unsampled = NPUStageMetrics("npu")
    unsampled.begin(metadata(0))
    assert unsampled.consume() is None and events.allocations == 0


def test_unfinished_retired_bank_is_not_reused(events: Any) -> None:
    metrics = NPUStageMetrics("npu")
    metrics.begin(metadata(0))
    first = metrics.events[0]["forward"][0].stamp
    events.now = 1.0
    metrics.begin(metadata(0, generation=2))
    assert not metrics.sampled and metrics.active is None
    assert metrics.events[0]["forward"][0].stamp == first
    events.complete = True
    metrics.begin(metadata(0, generation=3))
    assert metrics.sampled


@pytest.mark.parametrize("failure", ["record", "query", "elapsed"])  # type: ignore[misc]
def test_event_failures_disable_only_telemetry(events: Any, failure: str) -> None:
    metrics = NPUStageMetrics("npu")
    metrics.begin(metadata(0))
    events.failure = failure
    metrics.stop("forward")
    metrics.finish_stage()
    events.complete = True
    assert metrics.consume() is None
    assert not metrics.enabled


@pytest.mark.parametrize("operation", ["start", "stop"])  # type: ignore[misc]
def test_malformed_event_record_disables_only_telemetry(operation: str) -> None:
    metrics = NPUStageMetrics("npu")
    metrics.active = {}
    getattr(metrics, operation)("beam_select")
    assert not metrics.enabled and metrics.active is None


def test_rejected_replay_finishes_timing_without_publishing_a_sample(
    events: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.v1.worker.test_model_runner_patch_npu import _eager_stage_output
    from vllm_gr.v1.beam.dispatch import GR_WORKER_RESULT_ATTR, GRDeviceStateRef
    from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected
    from vllm_gr.v1.worker.npu.npu_beam_stage_runner import NPUEagerBeamStageRunner

    scheduled = _eager_stage_output(kind="prefill", batch_size=1, beam_width=2)
    metadata = next(iter(scheduled.gr_stage_metadata.values()))
    metadata.beam_params.max_tokens = 3
    metadata.is_last_stage = False
    metadata.output_device_state = GRDeviceStateRef(metadata.session_id, metadata.dispatch_id)
    metrics = NPUStageMetrics("npu")
    stage = object.__new__(NPUEagerBeamStageRunner)
    stage.worker = SimpleNamespace(device="npu", _gr_npu_stage_metrics=metrics)
    stage.closed = False
    stage.pending_plan = stage.execution_error = stage.session_request = None
    stage._rejected_stage = None
    monkeypatch.setattr(stage, "_validate_sequence", Mock())
    monkeypatch.setattr(stage, "_validate_session_trie_ids", Mock(return_value=None))
    original = Mock(side_effect=UserKVGraphReplayRejected("replay binding rejected"))

    assert stage.execute(scheduled, original) is None
    assert metrics.active is None
    assert {"stage_total", "forward"} <= metrics.stages[0]["used"]
    consume = Mock(side_effect=AssertionError("rejected timing was read"))
    monkeypatch.setattr(metrics, "consume", consume)
    result = getattr(stage.sample(), GR_WORKER_RESULT_ATTR)[metadata.session_id]
    assert result.finished and result.produced_token_count == 0
    assert not result.resources_released and result.metrics is None
    assert result.terminal_result.failure.code == "user_kv_replay_rejected"
    consume.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    "failure", ["record", "elapsed", "consume", "bad_payload", "initialize", "finish_stage", "d2h"]
)
def test_terminal_sample_isolates_event_errors_and_preserves_d2h_failure(
    events: Any, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    import torch

    from tests.helpers.gr_config import worker_config
    from tests.v1.worker.test_model_runner_patch_npu import (
        _eager_stage_output,
        _terminal_result_runner,
    )
    from vllm_gr.config import ConstraintConfig, ConstraintMode, GRConfig
    from vllm_gr.constraints.backend import ConstraintOutput
    from vllm_gr.v1.worker.npu.npu_beam_stage_adapter import NPUEagerStagePlan

    scheduled = _eager_stage_output(kind="prefill", batch_size=1, beam_width=2)
    stage_metadata = next(iter(scheduled.gr_stage_metadata.values()))
    stage_metadata.beam_params.max_tokens = 1
    stage_metadata.beam_params.dynamic_beam_widths = None
    stage_metadata.is_last_stage = True
    stage_metadata.output_device_state = None
    metrics = NPUStageMetrics("npu")
    events.failure = failure
    metrics.begin(stage_metadata)
    if failure == "consume":
        monkeypatch.setattr(
            metrics, "consume", Mock(side_effect=RuntimeError("telemetry read failed"))
        )
    elif failure == "bad_payload":
        monkeypatch.setattr(metrics, "consume", Mock(return_value={"bad_payload": object()}))
    stage = _terminal_result_runner(1)
    stage.worker = SimpleNamespace(
        device="cpu",
        _gr_npu_stage_metrics=metrics,
        _current_scheduler_output=scheduled,
        vllm_config=worker_config(GRConfig(constraint=ConstraintConfig(mode=ConstraintMode.NONE))),
        execute_model_state=None,
        kv_connector_output=None,
    )
    if failure == "initialize":
        from vllm_gr.v1.metrics import npu

        del stage.worker._gr_npu_stage_metrics
        monkeypatch.setattr(
            npu, "NPUStageMetrics", Mock(side_effect=RuntimeError("telemetry init failed"))
        )
    elif failure == "finish_stage":
        monkeypatch.setattr(
            metrics, "finish_stage", Mock(side_effect=RuntimeError("telemetry hook failed"))
        )
    stage.pending_plan = NPUEagerStagePlan.from_scheduler_output(scheduled)
    stage._rejected_stage = None
    stage.execution_error = None
    stage.attention_batch = None
    stage.logits = torch.zeros((1, 16))
    candidates = ConstraintOutput(
        torch.tensor([[11, 12]], dtype=torch.int32),
        torch.tensor([[-0.1, -0.2]]),
        torch.ones((1, 2), dtype=torch.bool),
    )
    monkeypatch.setattr(stage, "_select_unconstrained_candidates", lambda *_: candidates)
    original_to = torch.Tensor.to

    def copy(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if args and args[0] == "cpu":
            if failure not in ("initialize", "finish_stage"):
                assert metrics.active is None, "stage end must precede the existing terminal D2H"
            if failure == "d2h":
                raise RuntimeError("native D2H failure")
            events.complete = True
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", copy)
    if failure == "d2h":
        with pytest.raises(RuntimeError, match="native D2H failure"):
            stage.sample()
        assert not getattr(stage, "closed", False)
    else:
        output = stage.sample()
        result = next(iter(output.gr_worker_results.values()))
        if failure in ("consume", "bad_payload", "initialize"):
            assert result.metrics is None
        elif failure != "finish_stage":
            assert result.metrics == {"backend": "npu"}
        if failure == "initialize":
            npu.NPUStageMetrics.assert_called_once()
        assert result.resources_released and stage.closed
        assert stage.pending_plan is None
        assert result.terminal_result.failure is None
        assert result.terminal_result.output.items[0].sequences[0].token_ids == (11,)


@pytest.mark.parametrize("backend", ["cuda", "npu"])  # type: ignore[misc]
def test_device_stage_delivery_corrects_existing_phase_metrics(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.metrics import timer

    now = [1.0]
    monkeypatch.setattr(timer, "perf_counter", lambda: now[0])
    monkeypatch.setattr(
        BeamBatchExecutionView,
        "from_stage_metadata",
        lambda _: SimpleNamespace(input_width=8, output_width=8, candidate_top_k=8),
    )
    session = SimpleNamespace(
        _metrics_dispatch_timers={0: timer.WallTimer().start()},
        _metrics_started=True,
        _metrics_decode_timer=None,
        _metrics_decode_seconds=None,
        _metrics_prefill_seconds=None,
        _metrics_device_stage_seconds={},
        _metrics_prompt_work=((1064, 1064),),
        _metrics_prompt_total_window_samples=1,
        _metrics_prompt_aggregation_error=False,
        total_stages=3,
        owner_generation=1,
        batch_size=1,
    )
    stages = [
        {
            "sampled": True,
            "sid_level": sid,
            "stage_seconds": sid * 0.01,
            "timings": {"forward": sid * 0.009},
        }
        for sid in (1, 2, 3)
    ]
    receipt = SimpleNamespace(
        produced_token_count=1, terminal_result=None, metrics={"backend": backend}
    )
    if backend == "cuda":
        receipt.metrics.update(stages[0])
    now[0] = 1.001
    first = telemetry.stage_finished(
        session, SimpleNamespace(dispatch_id=0, stage_index=0), receipt, error=False
    )
    assert "stage_seconds" not in first
    assert session._metrics_decode_timer is None
    if backend == "npu":
        assert "prefill_seconds" not in first and session._metrics_prefill_seconds is None
    else:
        assert first["prefill_seconds"] == pytest.approx(0.01)
    session._metrics_dispatch_timers[1] = timer.WallTimer().start()
    receipt.metrics = {"backend": backend, **(stages[1] if backend == "cuda" else {})}
    second = telemetry.stage_finished(
        session, SimpleNamespace(dispatch_id=1, stage_index=1), receipt, error=False
    )
    session._metrics_dispatch_timers[2] = timer.WallTimer().start()
    receipt.metrics = {"backend": backend, "sampled": True}
    receipt.metrics.update({"stages": stages} if backend == "npu" else stages[2])
    now[0] = 1.500  # Host receipt includes queued Prefill; it is not Decode time.
    frame = telemetry.stage_finished(
        session, SimpleNamespace(dispatch_id=2, stage_index=2), receipt, error=False
    )
    terminal = telemetry.terminal_metrics(session, SimpleNamespace(failure=None, output=None))
    assert session._metrics_prefill_seconds == pytest.approx(0.01)
    assert terminal["decode_seconds"] == pytest.approx(0.05)
    assert terminal["prefill_decode_seconds"] == pytest.approx(0.06)
    registry = CollectorRegistry()
    collector = PrometheusMetricsCollector(registry)
    collector.observe("model", ("batch", 0), first)
    collector.observe("model", ("batch", 1), second)
    collector.observe("model", ("batch", 2), frame)
    collector.observe("model", ("batch", 2), frame)  # Duplicate terminal-stage receipt.
    collector.observe("model", ("batch", "terminal"), terminal)
    for sid in (1, 2, 3):
        labels = {"model": "model", "sid_level": str(sid)}
        assert registry.get_sample_value(
            "vllm_gr_stage_forward_seconds_sum", labels
        ) == pytest.approx(sid * 0.009)
        assert registry.get_sample_value("vllm_gr_stage_device_samples_total", labels) == 1
        assert registry.get_sample_value(
            "vllm_gr_stage_elapsed_seconds_sum", labels
        ) == pytest.approx(sid * 0.01)
        assert registry.get_sample_value("vllm_gr_stage_elapsed_seconds_count", labels) == 1
    for phase, seconds in (("prefill", 0.01), ("decode", 0.05), ("prefill_decode", 0.06)):
        assert registry.get_sample_value(
            f"vllm_gr_request_{phase}_seconds_sum", {"model": "model"}
        ) == pytest.approx(seconds)
        assert (
            registry.get_sample_value(f"vllm_gr_request_{phase}_seconds_count", {"model": "model"})
            == 1
        )
    assert registry.get_sample_value("vllm_gr_prompt_samples_total", {"model": "model"}) == 1
    assert (
        registry.get_sample_value(
            "vllm_gr_request_device_prefill_seconds_count", {"model": "model"}
        )
        is None
    )
    # Incomplete or unsampled device results must never fall back to early host receipts.
    session._metrics_prefill_seconds = session._metrics_decode_seconds = None
    session._metrics_device_stage_seconds.clear()
    session._metrics_dispatch_timers[2] = timer.WallTimer().start()
    receipt.metrics = {"backend": backend, "sampled": True}
    receipt.metrics.update({"stages": [stages[0], stages[2]]} if backend == "npu" else stages[2])
    telemetry.stage_finished(
        session, SimpleNamespace(dispatch_id=2, stage_index=2), receipt, error=False
    )
    assert "decode_seconds" not in telemetry.terminal_metrics(
        session, SimpleNamespace(failure=None, output=None)
    )
    session._metrics_dispatch_timers[2] = timer.WallTimer().start()
    failed = telemetry.stage_finished(
        session, SimpleNamespace(dispatch_id=2, stage_index=2), None, error=True
    )
    assert "stage_seconds" not in failed and "prefill_seconds" not in failed
