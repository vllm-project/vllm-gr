# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Startup graph publication is conditional on capture, release and GPU health."""

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.gr_config import (
    table_constraint,
    update_worker_config,
    worker_config,
)
from vllm_gr.config import GRConfig
from vllm_gr.config.models import DEFAULT_DEPLOYMENT, DeploymentOptions
from vllm_gr.v1.worker.cuda import gpu_beam_stage_runner as stages
from vllm_gr.v1.worker.cuda import stage_capture as startup
from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeCaptureUnsupported
from vllm_gr.v1.worker.cuda.gpu_stage_hooks import CudaStageHooks
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2
from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
    capture_multibatch_forward,
    get_v2_runtime,
)


# The test mypy group skips production imports, so it sees this base as Any.
class _OtherHooks(CudaStageHooksV2):  # type: ignore[misc]
    """A distinct hooks type, used to exercise the exact-type binding rule."""


def _capture_failed(worker: SimpleNamespace) -> bool:
    runtime = getattr(worker, "_gr_v2_runtime", None)
    return bool(
        runtime.capture_failed
        if runtime is not None
        else getattr(worker, "_gr_async_decode_graph_capture_failed", False)
    )


def _capture_error(worker: SimpleNamespace) -> str | None:
    runtime = getattr(worker, "_gr_v2_runtime", None)
    return (
        runtime.capture_error
        if runtime is not None
        else getattr(worker, "_gr_async_decode_graph_capture_error", None)
    )


CaptureRuntime = tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace, Mock, Mock]


@pytest.fixture  # type: ignore[misc]
def capture_runtime(monkeypatch: pytest.MonkeyPatch) -> CaptureRuntime:
    worker = SimpleNamespace(
        device="cuda",
        model_config=SimpleNamespace(enforce_eager=False),
        vllm_config=worker_config(
            GRConfig(
                deployment=DEFAULT_DEPLOYMENT,
                beam_max_width=4,
                beam_max_decode_steps=3,
                beam_worker_decision=True,
                beam_graph_enabled=True,
                constraint=table_constraint(),
            ),
            SimpleNamespace(
                scheduler_config=SimpleNamespace(async_scheduling=True, max_num_seqs=1)
            ),
        ),
        _gr_async_decode_graph_capture_failed=False,
        _gr_async_decode_graph_capture_error=None,
    )
    graph = SimpleNamespace(ready=True, clear=Mock())
    owner = SimpleNamespace(
        graph=None,
        closed=False,
        binding=object(),
        prepare_cpu=Mock(),
        _bind_attention=Mock(),
        input_ids=Mock(),
        positions=Mock(),
        execution_mask=Mock(),
        beam=SimpleNamespace(
            session=SimpleNamespace(context=SimpleNamespace(decode_step_buf=Mock())),
            workspace=SimpleNamespace(radix_scratch=None),
        ),
        capture_forward=Mock(return_value=graph),
        warmup_postprocess=Mock(),
        profile_final_output_scratch=Mock(),
    )

    def release(*args: Any, **kwargs: Any) -> None:
        assert owner.graph is None, "graph published before release"
        assert not _capture_failed(worker)
        owner.closed = True

    owner.release = Mock(side_effect=release)
    stream = Mock()

    def synchronize() -> None:
        assert owner.closed
        assert owner.graph is None, "graph published before synchronization"
        assert not _capture_failed(worker)

    stream.synchronize.side_effect = synchronize
    monkeypatch.setattr(stages, "get_stage_runner", Mock(return_value=owner))
    monkeypatch.setattr(torch, "Event", Mock(return_value=Mock()))
    monkeypatch.setattr(torch.cuda, "current_stream", Mock(return_value=stream))
    health = Mock()
    monkeypatch.setattr(torch.accelerator, "synchronize", health)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return worker, owner, graph, stream, health


def _capture(worker: SimpleNamespace, *, allow: bool = True) -> bool:
    return bool(capture_multibatch_forward(worker, allow_eager_fallback=allow))


@pytest.fixture  # type: ignore[misc]
def radix_capture_runtime(
    capture_runtime: CaptureRuntime, monkeypatch: pytest.MonkeyPatch
) -> tuple[CaptureRuntime, Mock]:
    from contextlib import nullcontext

    from vllm_gr.ops.cuda import beam_radix_topk as radix
    from vllm_gr.v1.worker.cuda.beam_search_runner import BeamSearchRunner

    _worker, owner, _graph, _stream, _health = capture_runtime
    workspace = SimpleNamespace(
        radix_scratch=object(),
        radix_graphs={},
        topk_scores=torch.empty(1, 4, 4),
    )
    runner = cast(Any, BeamSearchRunner.__new__(BeamSearchRunner))
    runner.workspace = workspace
    runner.workspace_index = 0
    runner._scratch = {
        "parent_scores": torch.empty(1, 4),
        "selection_mask": torch.ones(1, 16, dtype=torch.bool),
    }
    owner.beam.workspace = workspace
    owner.beam.runners = (runner,)
    operations = Mock()
    monkeypatch.setattr(radix, "beam_radix_topk_out", operations)
    monkeypatch.setattr(torch.cuda, "Stream", Mock(return_value=Mock()))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Mock(return_value=Mock()))
    monkeypatch.setattr(torch.cuda, "stream", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kwargs: nullcontext())
    return capture_runtime, operations


@pytest.mark.l1  # type: ignore[misc]
def test_radix_capture_refusal_preserves_forward_graph(
    radix_capture_runtime: tuple[CaptureRuntime, Mock],
) -> None:
    runtime, operations = radix_capture_runtime
    worker, owner, graph, stream, health = runtime
    operations.side_effect = [
        None,
        RuntimeError("operation not supported when stream is capturing"),
    ]

    assert _capture(worker)
    assert owner.graph is graph
    assert owner.beam.workspace.radix_graphs == {}
    assert operations.call_count == 2
    assert owner.closed
    health.assert_called_once_with(torch.device("cpu"))
    stream.synchronize.assert_called_once_with()
    graph.clear.assert_not_called()
    assert not get_v2_runtime(worker).capture_failed


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "phase,message",
    [
        ("warmup", "operation not supported when stream is capturing"),
        ("capture", "illegal memory access"),
        ("capture", "operation failed due to a previous error during capture"),
        ("capture", "shape mismatch"),
    ],
)
def test_radix_warmup_and_fatal_capture_failures_abort_startup(
    radix_capture_runtime: tuple[CaptureRuntime, Mock], phase: str, message: str
) -> None:
    runtime, operations = radix_capture_runtime
    worker, owner, graph, _stream, health = runtime
    error = RuntimeError(message)
    operations.side_effect = error if phase == "warmup" else [None, error]

    with pytest.raises(RuntimeError) as caught:
        _capture(worker)
    assert caught.value is error
    assert owner.graph is None
    assert owner.beam.workspace.radix_graphs == {}
    assert owner.closed
    graph.clear.assert_called_once_with()
    health.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("failure", ["capturing", "synchronize"])  # type: ignore[misc]
def test_radix_capture_refusal_requires_healthy_device(
    radix_capture_runtime: tuple[CaptureRuntime, Mock],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    runtime, operations = radix_capture_runtime
    worker, owner, graph, _stream, health = runtime
    operations.side_effect = [
        None,
        RuntimeError("operation not supported when stream is capturing"),
    ]
    if failure == "capturing":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        expected = "did not leave capture mode"
    else:
        health.side_effect = RuntimeError("illegal memory access")
        expected = "illegal memory access"

    with pytest.raises(RuntimeError, match=expected):
        _capture(worker)
    assert owner.graph is None
    assert owner.beam.workspace.radix_graphs == {}
    assert owner.closed
    graph.clear.assert_called_once_with()


@pytest.mark.parametrize("hooks_type", [CudaStageHooksV2])  # type: ignore[misc]
def test_success_publishes_only_after_release_and_sync(
    capture_runtime: CaptureRuntime,
    hooks_type: type[CudaStageHooks],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, owner, graph, stream, health = capture_runtime
    info = Mock()
    monkeypatch.setattr(startup.logger, "info", info)
    order: list[str] = []
    owner.warmup_postprocess.side_effect = lambda: order.append("warmup")
    release = owner.release.side_effect

    def ordered_release(*args: Any, **kwargs: Any) -> None:
        order.append("release")
        release(*args, **kwargs)

    owner.release.side_effect = ordered_release
    assert capture_multibatch_forward(worker)
    assert cast(Mock, stages.get_stage_runner).call_args.kwargs == {
        "hooks_type": hooks_type,
        "for_startup_capture": True,
    }
    decode = owner.prepare_cpu.call_args.args[0]
    assert decode.kv_blocks == ((0,),)
    assert decode.beam_params.max_tokens == 3
    assert decode.is_last_stage
    assert decode.input_device_state == startup.GRDeviceStateRef(decode.session_id, 0)
    assert decode.output_device_state == startup.GRDeviceStateRef(decode.session_id, 1)
    owner._bind_attention.assert_called_once_with(decode)
    owner.warmup_postprocess.assert_called_once()
    assert order == ["warmup", "release"]
    assert not hasattr(worker, "requests")
    assert owner.graph is graph
    owner.release.assert_called_once()
    stream.synchronize.assert_called_once()
    health.assert_not_called()
    graph.clear.assert_not_called()
    info.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_profile_only_capture_skips_postprocess_warmup(
    capture_runtime: CaptureRuntime,
) -> None:
    worker, owner, _graph, _stream, _health = capture_runtime
    assert capture_multibatch_forward(worker, profile_only=True)
    owner.warmup_postprocess.assert_not_called()
    owner.profile_final_output_scratch.assert_called_once_with()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("profile_only,budget", [(False, 3), (True, 3)])  # type: ignore[misc]
def test_startup_capture_bounds_decode_budget(
    capture_runtime: CaptureRuntime, profile_only: bool, budget: int
) -> None:
    from vllm_gr.config.models import ConstraintConfig, ConstraintMode

    worker, owner, _graph, _stream, _health = capture_runtime
    update_worker_config(
        worker,
        beam_max_decode_steps=16,
        constraint=ConstraintConfig(mode=ConstraintMode.NONE),
    )
    assert capture_multibatch_forward(worker, profile_only=profile_only)
    decode = owner.prepare_cpu.call_args.args[0]
    assert decode.beam_params.max_tokens == budget


@pytest.mark.l1  # type: ignore[misc]
def test_startup_capture_uses_table_depth_as_warmup_budget(
    capture_runtime: CaptureRuntime,
) -> None:
    from dataclasses import replace

    from vllm_gr.config.models import ConstraintConfig, ConstraintMode

    worker, owner, _graph, _stream, _health = capture_runtime
    config = GRConfig.from_vllm_config(worker.vllm_config)
    assert config.constraint is not None and config.constraint.table is not None
    table = replace(config.constraint.table, enabled=True)
    update_worker_config(
        worker,
        beam_max_decode_steps=5,
        constraint=ConstraintConfig(mode=ConstraintMode.TABLE, table=table),
    )
    assert capture_multibatch_forward(worker)
    decode = owner.prepare_cpu.call_args.args[0]
    assert decode.beam_params.max_tokens == 3


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "hooks_type,profile_only",
    [(CudaStageHooksV2, False), (CudaStageHooksV2, True)],
)
def test_startup_summarizes_radix_capture_across_batches(
    capture_runtime: CaptureRuntime,
    hooks_type: type[CudaStageHooks],
    profile_only: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.worker.cuda.beam_radix_selection_graph import (
        BeamRadixSelectionGraph,
    )
    from vllm_gr.v1.worker.cuda.beam_search_runner import BeamSearchRunner

    worker, owner, graph, _stream, _health = capture_runtime
    update_worker_config(
        worker,
        enable_radix_topk=True,
        deployment=DeploymentOptions(beam_batch_sizes=(2, 4)),
    )
    worker.vllm_config.scheduler_config.max_num_seqs = 4
    workspace = SimpleNamespace(
        radix_scratch=object(),
        radix_graphs={},
        topk_scores=torch.empty(4, 4, 4),
    )
    owner.beam.workspace = workspace
    runners = []
    for row in range(4):
        runner = cast(Any, BeamSearchRunner.__new__(BeamSearchRunner))
        runner.workspace = workspace
        runner.workspace_index = row
        runner._scratch = {
            "parent_scores": torch.empty(4),
            "selection_mask": torch.empty(16, dtype=torch.bool),
        }
        runners.append(runner)

    def prepare_stage(
        _worker: SimpleNamespace, scheduled: SimpleNamespace, **_kwargs: Any
    ) -> SimpleNamespace:
        owner.graph = None
        owner.closed = False
        owner.beam.runners = runners[: len(scheduled.num_scheduled_tokens)]
        return owner

    monkeypatch.setattr(stages, "get_stage_runner", prepare_stage)

    # Row 0 is reused. Row 1 succeeds on retry, and only row 2 uses eager Radix.
    capture_results = iter((object(), None, None, object(), object()))

    def capture_selection(*_args: Any) -> object | None:
        assert owner.capture_forward.call_count == owner.release.call_count + 1
        return next(capture_results)

    capture = Mock(side_effect=capture_selection)
    monkeypatch.setattr(BeamRadixSelectionGraph, "capture", capture)
    info = Mock()
    monkeypatch.setattr(startup.logger, "info", info)

    assert capture_multibatch_forward(worker, profile_only=profile_only)
    assert [call.args[1].data_ptr() for call in capture.call_args_list] == [
        workspace.topk_scores[row].data_ptr() for row in (0, 1, 2, 3, 1)
    ]
    assert owner.graph is graph
    if profile_only:
        info.assert_not_called()
    else:
        info.assert_called_once_with(
            "Radix selection startup capture: captured_rows=%d, eager_rows=%d", 3, 1
        )


@pytest.mark.parametrize("batch_size", range(1, 9))  # type: ignore[misc]
def test_opt_in_startup_capture_uses_requested_rows(
    capture_runtime: CaptureRuntime, monkeypatch: pytest.MonkeyPatch, batch_size: int
) -> None:
    update_worker_config(
        capture_runtime[0], deployment=DeploymentOptions(beam_batch_sizes=(batch_size,))
    )
    worker, owner, _graph, _stream, _health = capture_runtime
    worker.vllm_config.scheduler_config.max_num_seqs = batch_size
    assert capture_multibatch_forward(worker)
    scheduled = cast(Mock, stages.get_stage_runner).call_args.args[1]
    prefill = scheduled.gr_stage_metadata["__async_scheduling_startup_capture__"]
    decode = owner.prepare_cpu.call_args.args[0]
    assert not prefill.is_last_stage
    assert len(prefill.request_ids) == batch_size
    assert prefill.num_prompt_tokens == batch_size
    assert prefill.num_prompt_tokens_by_request == (1,) * batch_size
    assert scheduled.num_scheduled_tokens == dict.fromkeys(prefill.request_ids, 1)
    assert decode.kv_blocks == ((0,),) * batch_size
    owner.release.assert_called_once()


def test_cuda_startup_skips_batches_above_capacity(
    capture_runtime: CaptureRuntime,
) -> None:
    worker, owner, *_ = capture_runtime
    update_worker_config(worker, deployment=DeploymentOptions(beam_batch_sizes=(4,)))
    assert not capture_multibatch_forward(worker)
    owner.capture_forward.assert_not_called()


def test_prefix_calibration_precedes_decode_capture(
    capture_runtime: CaptureRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.attention.backends import beam_prefix_calibrate as calibrate

    events: list[str] = []
    initialize = Mock(side_effect=lambda worker: events.append("calibration"))
    capture = Mock(side_effect=lambda *args, **kwargs: events.append("capture"))
    monkeypatch.setattr(calibrate, "ensure_prefix_calibration", initialize)
    monkeypatch.setattr(startup, "_capture_batch", capture)
    worker = capture_runtime[0]

    assert capture_multibatch_forward(worker)
    initialize.assert_called_once_with(worker)
    assert events == ["calibration", "capture"]


@pytest.mark.parametrize("raw", ["0", "9", "-1", "1.5", "invalid", ""])  # type: ignore[misc]
def test_invalid_capture_batch_list(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    with pytest.raises(ValueError):
        DeploymentOptions.from_mapping({"beam_batch_sizes": raw})


def test_default_capture_batch_list() -> None:
    assert DEFAULT_DEPLOYMENT.beam_batch_sizes == (1, 2, 4)


def test_single_step_skips_decode_capture(capture_runtime: CaptureRuntime) -> None:
    worker, owner, _graph, _stream, _health = capture_runtime
    update_worker_config(worker, beam_max_decode_steps=1)

    assert not capture_multibatch_forward(worker)
    assert not capture_multibatch_forward(worker)
    cast(Mock, stages.get_stage_runner).assert_not_called()
    owner.capture_forward.assert_not_called()
    owner.release.assert_not_called()
    assert not hasattr(worker, "_gr_gpu_stage_runner")
    assert getattr(getattr(worker, "_gr_v2_runtime", None), "startup_failures", None) is None


def test_recoverable_failure_records_reason_only_after_cleanup(
    capture_runtime: CaptureRuntime,
) -> None:
    worker, owner, _graph, stream, health = capture_runtime
    owner.capture_forward.side_effect = BeamDecodeCaptureUnsupported("capture unsupported")
    assert not _capture(worker)
    assert _capture_failed(worker)
    assert _capture_error(worker) == "capture unsupported"
    assert owner.graph is None and owner.closed
    owner.release.assert_called_once()
    health.assert_called_once_with(worker.device)
    stream.synchronize.assert_called_once()
    assert not stages.should_replay_decode_graph(
        worker, owner.graph, capture_failed=get_v2_runtime(worker).capture_failed
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    "error",
    [
        ValueError("invalid input"),
        RuntimeError("operation not supported when stream is capturing"),
    ],
)
def test_unclassified_failure_cannot_enable_fallback(
    capture_runtime: CaptureRuntime, error: Exception
) -> None:
    worker, owner, _graph, _stream, health = capture_runtime
    owner.capture_forward.side_effect = error
    with pytest.raises(type(error)) as raised:
        _capture(worker)
    assert raised.value is error
    assert not _capture_failed(worker)
    assert owner.graph is None
    owner.release.assert_called_once()
    health.assert_not_called()


@pytest.mark.parametrize("recoverable", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("phase", ["release", "sync"])  # type: ignore[misc]
def test_cleanup_failure_never_publishes_graph_or_fallback(
    capture_runtime: CaptureRuntime, recoverable: bool, phase: str
) -> None:
    worker, owner, graph, stream, _health = capture_runtime
    if recoverable:
        owner.capture_forward.side_effect = BeamDecodeCaptureUnsupported("capture unsupported")
    error = RuntimeError("operation not supported when stream is capturing")
    (owner.release if phase == "release" else stream.synchronize).side_effect = error
    with pytest.raises(RuntimeError) as raised:
        _capture(worker)
    assert raised.value is error
    assert not _capture_failed(worker)
    assert _capture_error(worker) is None
    assert owner.graph is None
    assert graph.clear.call_count == int(not recoverable)


def test_failed_device_health_check_cannot_enable_fallback(capture_runtime: CaptureRuntime) -> None:
    worker, owner, _graph, _stream, health = capture_runtime
    owner.capture_forward.side_effect = BeamDecodeCaptureUnsupported("capture unsupported")
    health.side_effect = RuntimeError("CUDA illegal memory access")
    with pytest.raises(RuntimeError, match="illegal memory"):
        _capture(worker)
    assert not _capture_failed(worker)
    assert owner.graph is None
    owner.release.assert_called_once()


def test_capture_mode_must_have_ended(
    capture_runtime: CaptureRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, owner, _graph, _stream, health = capture_runtime
    owner.capture_forward.side_effect = BeamDecodeCaptureUnsupported("capture unsupported")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="did not leave capture mode"):
        _capture(worker)
    assert not _capture_failed(worker)
    health.assert_not_called()


def test_successful_release_must_close_owner(capture_runtime: CaptureRuntime) -> None:
    worker, owner, graph, _stream, _health = capture_runtime
    owner.release.side_effect = None
    with pytest.raises(RuntimeError, match="resources were not released"):
        _capture(worker)
    assert owner.graph is None
    graph.clear.assert_called_once()


@pytest.mark.parametrize("ready", [False, True])  # type: ignore[misc]
def test_repeated_startup_accepts_only_completed_capture(
    capture_runtime: CaptureRuntime, ready: bool
) -> None:
    worker, owner, graph, _stream, _health = capture_runtime
    worker._gr_gpu_stage_runner = owner
    get_v2_runtime(worker).startup_failures = {}
    worker._beam_decode_graph = graph
    graph.select = Mock(return_value=graph)
    owner.hooks = CudaStageHooksV2(worker)
    owner.graph = graph
    owner.closed = ready
    if ready:
        assert _capture(worker)
    else:
        with pytest.raises(RuntimeError, match="incomplete capture state"):
            _capture(worker)
    owner.capture_forward.assert_not_called()
    cast(Mock, stages.get_stage_runner).assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_repeated_startup_rejects_different_hooks_without_recapture(
    capture_runtime: CaptureRuntime,
) -> None:
    worker, owner, graph, _stream, _health = capture_runtime
    worker._gr_gpu_stage_runner = owner
    get_v2_runtime(worker).startup_failures = {}
    worker._beam_decode_graph = graph
    graph.select = Mock(return_value=graph)
    hooks = _OtherHooks(worker)
    owner.hooks = hooks
    owner.graph = graph
    owner.closed = True
    with pytest.raises(ValueError, match="hooks cannot change"):
        _capture(worker)
    assert owner.hooks is hooks
    assert owner.graph is graph
    assert owner.closed
    assert get_v2_runtime(worker).startup_failures == {}
    graph.select.assert_not_called()
    owner.capture_forward.assert_not_called()
    cast(Mock, stages.get_stage_runner).assert_not_called()


def test_decode_graph_capture_failure_falls_back_only_when_recorded() -> None:
    worker = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        vllm_config=worker_config(
            GRConfig(
                deployment=DEFAULT_DEPLOYMENT,
                beam_graph_enabled=True,
            )
        ),
        _gr_async_decode_graph_capture_failed=True,
    )
    assert stages.should_replay_decode_graph(worker, graph=None) is False

    worker._gr_async_decode_graph_capture_failed = False
    with pytest.raises(RuntimeError, match="requires successful startup capture"):
        stages.should_replay_decode_graph(worker, graph=None)

    assert stages.should_replay_decode_graph(worker, graph=SimpleNamespace(ready=True)) is True
    with pytest.raises(RuntimeError, match="not ready"):
        stages.should_replay_decode_graph(worker, graph=SimpleNamespace(ready=False))
    worker._gr_async_decode_graph_capture_failed = True
    with pytest.raises(RuntimeError, match="failed.*published"):
        stages.should_replay_decode_graph(worker, graph=SimpleNamespace(ready=True))
    worker.model_config.enforce_eager = True
    assert stages.should_replay_decode_graph(worker, graph=None) is False


def test_startup_batch_plan_is_shared(
    capture_runtime: CaptureRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    update_worker_config(capture_runtime[0], deployment=DeploymentOptions(beam_batch_sizes=(2, 4)))
    worker = capture_runtime[0]
    worker.vllm_config.scheduler_config.max_num_seqs = 4
    capture = Mock(return_value=None)
    monkeypatch.setattr(startup, "_capture_batch", capture)
    assert capture_multibatch_forward(worker)
    assert [call.args[1] for call in capture.call_args_list] == [4, 2]
    assert getattr(getattr(worker, "_gr_v2_runtime", None), "startup_failures", None) is not None


def test_missing_decode_graph_is_not_captured_lazily() -> None:
    graph = SimpleNamespace(ready=False, replay=Mock(return_value="hidden"))
    graph.capture = Mock(side_effect=lambda *args, **kwargs: setattr(graph, "ready", True))
    worker = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        vllm_config=worker_config(
            GRConfig(
                deployment=DEFAULT_DEPLOYMENT,
                beam_graph_enabled=True,
            )
        ),
        model=SimpleNamespace(compute_logits=Mock(return_value="logits")),
    )
    owner = SimpleNamespace(
        bindings=(object(), object()),
        beam=SimpleNamespace(state=SimpleNamespace(beam_width=4)),
        # ``prepare_cpu`` always publishes the stage buffers before
        # ``decode_logits`` runs; the graph geometry is keyed by the live
        # input width, not the configured beam width.
        inputs=SimpleNamespace(width=4),
        dynamic=None,
        graph=None,
        # Vocabulary slicing is opt-in; a stage without a request keeps the
        # monolithic LM head.
        _head_slice_request=0,
        _head_buffers=SimpleNamespace(release_full=Mock(), release_slice=Mock()),
        _forward_hidden=Mock(),
        _decode_logits=Mock(return_value="logits"),
        _forward=Mock(),
    )
    hooks = CudaStageHooksV2(worker)
    hooks.decode_graph = Mock(return_value=graph)
    with pytest.raises(RuntimeError, match="not ready"):
        hooks.decode_logits(owner)
    graph.capture.assert_not_called()
    graph.replay.assert_not_called()


def test_eager_decode_keeps_forward_entry_and_slices_before_logits() -> None:
    worker = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        vllm_config=worker_config(GRConfig(deployment=DEFAULT_DEPLOYMENT, beam_graph_enabled=True)),
    )
    owner = SimpleNamespace(
        bindings=(object(),),
        inputs=SimpleNamespace(width=4),
        dynamic=None,
        graph=None,
        _head_slice_request=0,
        _head_buffers=SimpleNamespace(release_full=Mock(), release_slice=Mock()),
        _forward=Mock(return_value="logits"),
        _forward_hidden=Mock(),
        _decode_logits=Mock(return_value="logits"),
    )
    hooks = CudaStageHooksV2(worker)
    assert hooks.supports_transposed_head

    assert hooks.decode_logits(owner) == "logits"
    owner._forward.assert_called_once_with()
    owner._forward_hidden.assert_not_called()

    # The shared head helper stages hidden states in owner storage instead of
    # aliasing the graph's replay buffer, then skips the monolithic logits.
    owner._hidden_staging = None
    hidden = torch.zeros((2, 4))
    owner._head_slice_request = 16
    owner.head_slice_cols = Mock(return_value=16)
    assert stages._hidden_logits(owner, hidden) is None
    assert owner.hidden is not hidden
    assert torch.equal(owner.hidden, hidden)
    assert owner._active_slice_cols == 16
    owner._decode_logits.assert_not_called()

    # A later replay writes the graph output in place; the staged copy must not
    # change, and a smaller stage reuses the same high-water-mark buffer.
    staged_buffer = owner._hidden_staging
    hidden.fill_(7)
    assert torch.equal(owner.hidden, torch.zeros((2, 4)))
    smaller = torch.ones((1, 4))
    assert stages._hidden_logits(owner, smaller) is None
    assert owner._hidden_staging is staged_buffer
    assert torch.equal(owner.hidden, smaller)


@pytest.mark.parametrize("sliced", [False, True])  # type: ignore[misc]
def test_graph_replay_consumes_hidden_through_shared_logits(sliced: bool) -> None:
    hidden = torch.zeros((2, 4))
    graph = SimpleNamespace(ready=True, replay=Mock(return_value=hidden))
    worker = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        vllm_config=worker_config(GRConfig(deployment=DEFAULT_DEPLOYMENT, beam_graph_enabled=True)),
    )
    owner = SimpleNamespace(
        bindings=(object(),),
        inputs=SimpleNamespace(width=4),
        dynamic=None,
        graph=None,
        _head_slice_request=16 if sliced else 0,
        _head_buffers=SimpleNamespace(release_full=Mock(), release_slice=Mock()),
        _hidden_staging=None,
        head_slice_cols=Mock(return_value=16),
        _forward_hidden=Mock(),
        _decode_logits=Mock(return_value="logits"),
        _forward=Mock(return_value="eager"),
    )
    hooks = CudaStageHooksV2(worker)
    hooks.decode_graph = Mock(return_value=graph)

    result = hooks.decode_logits(owner)
    if sliced:
        assert result is None
        assert owner.hidden is not hidden
        assert torch.equal(owner.hidden, hidden)
        assert owner._active_slice_cols == 16
        owner._decode_logits.assert_not_called()
        # A subsequent replay may overwrite the graph's output buffer.
        hidden.fill_(7)
        assert torch.equal(owner.hidden, torch.zeros((2, 4)))
    else:
        assert result == "logits"
        owner._decode_logits.assert_called_once_with(hidden)
    graph.replay.assert_called_once_with()
    owner._forward.assert_not_called()


def test_mode_switch_releases_the_inactive_logits_buffer() -> None:
    layout = (torch.empty((4, 8)), torch.Event())
    buffers = stages._HeadLogits(layout, torch.device("cpu"))
    assert buffers.full_buffer(3) is not None
    assert buffers.slice_buffer(3, 4) is not None
    owner = SimpleNamespace(
        _head_slice_request=4,
        _head_buffers=buffers,
        _hidden_staging=None,
        hidden=None,
        _active_slice_cols=0,
        head_slice_cols=Mock(return_value=4),
        _decode_logits=Mock(return_value="logits"),
    )

    # A slicing stage drops the full-vocabulary buffer; it used ~344 MiB at
    # 1023 rows and must not survive beside the slice buffer.
    assert stages._hidden_logits(owner, torch.zeros((3, 4))) is None
    assert buffers.full is None
    assert buffers.slice is not None

    # A monolithic stage drops the slice buffer, so only one mode is retained.
    owner.head_slice_cols.return_value = 0
    assert stages._hidden_logits(owner, torch.zeros((3, 4))) == "logits"
    assert buffers.slice is None


@pytest.mark.parametrize("sizes", [(1, 2, 4), (1, 3, 7), (1, 6, 8)])  # type: ignore[misc]
def test_v2_decode_captures_only_configured_batches(
    capture_runtime: CaptureRuntime, monkeypatch: pytest.MonkeyPatch, sizes: tuple[int, ...]
) -> None:
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import (
        should_replay_decode_graph_v2,
    )

    worker = capture_runtime[0]
    worker.vllm_config.scheduler_config.max_num_seqs = 8
    update_worker_config(worker, deployment=DeploymentOptions(beam_batch_sizes=sizes))
    capture = Mock(return_value=None)
    monkeypatch.setattr(startup, "_capture_batch", capture)
    assert capture_multibatch_forward(worker)
    assert [call.args[1] for call in capture.call_args_list] == list(reversed(sizes))
    for batch in range(1, 9):
        if batch in sizes:
            with pytest.raises(RuntimeError, match="successful startup capture"):
                should_replay_decode_graph_v2(worker, None, batch_size=batch)
        else:
            assert not should_replay_decode_graph_v2(worker, None, batch_size=batch)
            with pytest.raises(RuntimeError, match="Unconfigured Decode shape"):
                should_replay_decode_graph_v2(worker, object(), batch_size=batch)


@pytest.mark.l1  # type: ignore[misc]
def test_startup_failures_keep_deployment_order(
    capture_runtime: CaptureRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = capture_runtime[0]
    worker.vllm_config.scheduler_config.max_num_seqs = 4

    def refuse(worker: SimpleNamespace, batch: int, **kwargs: Any) -> str:
        return f"unsupported B={batch}"

    monkeypatch.setattr(startup, "_capture_batch", refuse)
    assert not capture_multibatch_forward(worker)
    assert list(get_v2_runtime(worker).startup_failures or {}) == [1, 2, 4]
    assert _capture_error(worker) == "unsupported B=1"


def test_startup_failure_is_local_to_batch(
    capture_runtime: CaptureRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import (
        should_replay_decode_graph_v2 as should_replay_decode_graph,
    )

    worker = capture_runtime[0]
    worker.vllm_config.scheduler_config.max_num_seqs = 4
    captured = []

    def capture(worker: SimpleNamespace, b: int, **kwargs: Any) -> str | None:
        captured.append(b)
        return "capture unsupported" if b == 2 else None

    monkeypatch.setattr(startup, "_capture_batch", capture)
    assert capture_multibatch_forward(worker)
    assert captured == [4, 2, 1]
    assert get_v2_runtime(worker).startup_failures == {2: "capture unsupported"}
    assert not _capture_failed(worker)
    assert not should_replay_decode_graph(worker, None, batch_size=2)
    assert should_replay_decode_graph(worker, SimpleNamespace(ready=True), batch_size=4)
    with pytest.raises(RuntimeError, match="not ready"):
        should_replay_decode_graph(worker, SimpleNamespace(ready=False), batch_size=4)


pytestmark = pytest.mark.cpu_test


def _fake_warmup_owner() -> Any:
    owner = cast(Any, object.__new__(stages.GPUBeamStageRunner))
    state = SimpleNamespace(
        device=torch.device("cpu"),
        beam_width=4,
        max_new_tokens=3,
        num_generated_tokens=torch.zeros(1, dtype=torch.int32),
        is_finished=torch.zeros(1, dtype=torch.bool),
        error_code=torch.zeros(1, dtype=torch.int32),
    )
    owner.beam = SimpleNamespace(
        state=state,
        runners=(Mock(),),
        warmup_reset=Mock(),
        workspace=SimpleNamespace(flash_logits=None),
    )
    owner.bindings = (object(),)
    owner.device_control = torch.zeros((2, 1, 4), dtype=torch.int32)[..., :3]
    owner.temperatures = torch.zeros(4, dtype=torch.float32)
    owner.prefixes = torch.zeros((4, 3), dtype=torch.int32)
    owner.tokens = torch.zeros((4, 4), dtype=torch.int32)
    owner.scores = torch.zeros((4, 4), dtype=torch.float32)
    owner.valid = torch.ones((4, 4), dtype=torch.bool)
    owner.counts = torch.zeros(4, dtype=torch.int32)
    owner.worker = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: 16, dtype=torch.float16)
    )
    owner.previous = SimpleNamespace(
        beam_params=SimpleNamespace(temperature=0.0),
        output_options=SimpleNamespace(include_stop_token=True, include_cumulative_logprob=True),
    )
    owner.prepared = object()
    owner.metadata = object()
    owner.backend = None
    owner.gr_settings = SimpleNamespace(topk_select="i64", topk_keep=8, result_width=None)
    owner.unconstrained_topk_scratch = None
    owner._head_layout = None
    owner._head_slice_request = 0
    owner._head_slice_min_rows = 1024
    owner._head_slice_max_bytes = 128 * 2**20
    owner._head_buffers = SimpleNamespace(
        release_slice=Mock(),
        release_full=Mock(),
        slice_buffer=Mock(return_value=object()),
        can_project_wide=Mock(return_value=False),
    )
    owner._active_slice_cols = 0
    return owner


def _patch_warmup_stages(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    mocks = SimpleNamespace(
        snapshot=Mock(),
        prepare=Mock(),
        write=Mock(),
        bind=Mock(),
        allocate=Mock(return_value=SimpleNamespace(top_k=4, vocab_size=16)),
        topk=Mock(),
        final=Mock(),
    )
    monkeypatch.setattr(stages, "snapshot_admit_control_cuda", mocks.snapshot)
    monkeypatch.setattr(stages, "prepare_prefill_stage_cuda", mocks.prepare)
    monkeypatch.setattr(stages, "write_stage_control_cuda", mocks.write)
    monkeypatch.setattr(stages, "bind_device_inputs", mocks.bind)
    monkeypatch.setattr(stages, "allocate_unconstrained_topk_scratch", mocks.allocate)
    monkeypatch.setattr(stages, "unconstrained_topk_out", mocks.topk)
    monkeypatch.setattr(stages, "GPUBeamFinalOutput", mocks.final)
    return mocks


@pytest.mark.l1  # type: ignore[misc]
def test_profile_final_output_scratch_holds_output_during_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    _patch_warmup_stages(monkeypatch)
    order: list[str] = []
    output = SimpleNamespace(layout=SimpleNamespace(fixed_columns=False))

    def record_final(self: Any, previous: Any, *, include_parent_beam_indices: bool = False) -> Any:
        order.append("final")
        return output

    monkeypatch.setattr(stages.GPUBeamStageRunner, "_warmup_final_output", record_final)

    def record_candidates(self: Any, previous: Any, *, launch: bool = True) -> None:
        order.append("candidates")

    monkeypatch.setattr(stages.GPUBeamStageRunner, "_warmup_candidates", record_candidates)
    monkeypatch.setattr(stages.GPUBeamStageRunner, "_warmup_shorter_budgets", Mock())
    owner.profile_final_output_scratch()
    assert order == ["final", "candidates"]


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_shorter_budgets_skips_table_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    owner.backend = object()
    owner.beam.state.candidate_width = 4
    owner.beam.state.completed_capacity = 36
    owner.beam.state.device = torch.device("cuda")
    owner.previous.beam_params = SimpleNamespace(temperature=0.0, length_penalty=1.0)
    short_output = Mock()
    monkeypatch.setattr(stages.GPUBeamStageRunner, "_warmup_short_output", short_output)
    owner._warmup_shorter_budgets(owner.previous, launch=False)
    short_output.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_profile_final_output_scratch_mirrors_short_budget_transients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    _patch_warmup_stages(monkeypatch)
    short = Mock()
    monkeypatch.setattr(stages.GPUBeamStageRunner, "_warmup_shorter_budgets", short)
    owner.profile_final_output_scratch()
    short.assert_called_once_with(owner.previous, launch=False)


@pytest.mark.l1  # type: ignore[misc]
def test_unconstrained_scratch_rebuilds_when_selector_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    device = torch.device("cpu")
    owner._unconstrained_scratch(4, 16, device)
    assert mocks.allocate.call_count == 1
    owner._unconstrained_scratch(4, 16, device)
    assert mocks.allocate.call_count == 1
    owner.gr_settings = SimpleNamespace(topk_select="flash", topk_keep=8, result_width=None)
    owner._unconstrained_scratch(4, 16, device)
    assert mocks.allocate.call_count == 2


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("configured,expected", [(None, 4), (16, 16)])  # type: ignore[misc]
def test_warmup_result_width_uses_deployment_default(configured: int | None, expected: int) -> None:
    owner = cast(Any, object.__new__(stages.GPUBeamStageRunner))
    owner.gr_settings = SimpleNamespace(result_width=configured)
    owner.beam = SimpleNamespace(state=SimpleNamespace(beam_width=4))
    assert owner._warmup_result_width() == expected


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_postprocess_covers_stage_boundary_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    owner.warmup_postprocess()
    state = owner.beam.state
    # Device control rows are padded to 16 bytes, so both slots share one
    # pointer alignment and warm it once.
    slot_alignments = [owner.device_control[slot, 0].data_ptr() % 16 for slot in range(2)]
    assert slot_alignments[0] == slot_alignments[1]
    assert mocks.snapshot.call_count == 1
    assert mocks.prepare.call_count == 1
    assert mocks.write.call_count == 1
    control = owner.device_control[0, 0]
    snapshot_args = mocks.snapshot.call_args_list[0].args
    assert snapshot_args[0] is state.num_generated_tokens
    assert snapshot_args[1].data_ptr() == control.data_ptr()
    assert snapshot_args[2] == 1
    prepare_kwargs = mocks.prepare.call_args_list[0].kwargs
    assert prepare_kwargs["num_generated"] is state.num_generated_tokens
    assert prepare_kwargs["control"].data_ptr() == control.data_ptr()
    assert prepare_kwargs["temperatures"] is owner.temperatures
    assert prepare_kwargs["prefixes"] is owner.prefixes
    assert prepare_kwargs["batch_size"] == 1
    assert prepare_kwargs["temperature"] == 0.0
    write_args = mocks.write.call_args_list[0].args
    assert write_args[0] is state.num_generated_tokens
    assert write_args[1] is state.is_finished
    assert write_args[2] is state.error_code
    assert write_args[3].data_ptr() == control.data_ptr()
    assert write_args[4] == 1
    # Bind each Decode step after its predecessor: (step, columns) = (0, 1),
    # then (1, 2), so both scalar specializations compile during warmup.
    assert [(c.args, c.kwargs) for c in mocks.bind.call_args_list] == [
        ((owner.prepared, owner), {"decode_step": 0}),
        ((owner.prepared, owner), {"decode_step": 1}),
    ]


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_postprocess_covers_unconstrained_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    owner.warmup_postprocess()
    mocks.allocate.assert_called_once_with(
        batch_size=4,
        vocab_size=16,
        top_k=4,
        device=torch.device("cpu"),
        keep_limit=8,
        select="i64",
        flash_logits=None,
    )
    shapes = sorted(tuple(call.args[0].shape) for call in mocks.topk.call_args_list)
    assert shapes == [(1, 16), (4, 16)]
    for call in mocks.topk.call_args_list:
        logits, temperatures, top_k, scratch, tokens, scores, valid, counts = call.args
        assert logits.dtype == torch.float16
        assert temperatures.numel() == logits.shape[0]
        assert top_k == 4
        assert scratch is owner.unconstrained_topk_scratch
        assert tuple(tokens.shape) == (logits.shape[0], 4)
        assert call.kwargs == {"unit_temperature": True, "allow_scaled_flash": True}
    owner._head_buffers.release_slice.assert_called_once_with()
    owner._head_buffers.release_full.assert_called_once_with()
    assert owner._active_slice_cols == 0


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_postprocess_skips_unconstrained_candidates_with_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    owner.backend = object()
    mocks = _patch_warmup_stages(monkeypatch)
    owner.warmup_postprocess()
    mocks.topk.assert_not_called()
    mocks.allocate.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_postprocess_covers_sliced_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    owner._head_slice_request = stages.SLICE_AUTO
    owner._head_layout = (torch.empty((8, 16), dtype=torch.float16), object())
    owner.head_slice_cols = Mock(return_value=16)
    owner._select_from_hidden_slices = Mock()
    owner.warmup_postprocess()
    # Prefill always uses the full-vocabulary path; only Decode slices.
    topk_shapes = sorted(tuple(call.args[0].shape) for call in mocks.topk.call_args_list)
    assert topk_shapes == [(1, 16)]
    hidden_shapes = sorted(
        tuple(call.args[0].shape) for call in owner._select_from_hidden_slices.call_args_list
    )
    assert hidden_shapes == [(4, 8)]
    assert owner._select_from_hidden_slices.call_args.kwargs == {
        "decode_step": 0,
        "observe_order": False,
        "warm_flash_fallback": True,
    }
    mocks.allocate.assert_called_once_with(
        batch_size=4,
        vocab_size=16,
        top_k=4,
        device=torch.device("cpu"),
        keep_limit=8,
        select="i64",
        flash_logits=None,
    )


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_packs_completed_beams_before_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    order: list[str] = []
    runner = owner.beam.runners[0]
    runner._warmup_prefill = Mock(side_effect=lambda _candidates=None: order.append("prefill"))
    runner._warmup_decode_step = Mock(
        side_effect=lambda step, _candidates=None: order.append(f"decode-{step}")
    )
    mocks.bind.side_effect = lambda _prepared, _owner, *, decode_step: order.append(
        f"bind-{decode_step}"
    )
    owner.beam.warmup_reset = Mock(side_effect=lambda: order.append("reset"))
    packed = Mock()
    packed.warmup = Mock(side_effect=lambda _owner: order.append("pack"))
    mocks.final.return_value = packed
    owner.warmup_postprocess()
    assert order == [
        "prefill",
        "bind-0",
        "decode-0",
        "bind-1",
        "decode-1",
        "pack",
        "reset",
    ]


@pytest.mark.l1  # type: ignore[misc]
def test_profile_allocates_final_output_before_sliced_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    owner._head_slice_request = stages.SLICE_AUTO
    owner._head_layout = (torch.empty((8, 16), dtype=torch.float16), object())
    owner.head_slice_cols = Mock(return_value=16)
    mocks = _patch_warmup_stages(monkeypatch)
    order: list[str] = []

    def allocate(**kwargs: Any) -> SimpleNamespace:
        order.append("candidates")
        return SimpleNamespace(top_k=4, vocab_size=16)

    def final(*args: Any, **kwargs: Any) -> Mock:
        order.append("final")
        return Mock()

    mocks.allocate.side_effect = allocate
    mocks.final.side_effect = final
    owner.profile_final_output_scratch()
    assert order == ["final", "candidates"]
    # The same slice tile shape is acquired without launching a GEMM.
    owner._head_buffers.slice_buffer.assert_called_once_with(4, 16)
    owner._head_buffers.release_slice.assert_called_once_with()
    owner._head_buffers.release_full.assert_called_once_with()
    mocks.topk.assert_not_called()
    assert owner._active_slice_cols == 0


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_and_profile_reuse_flash_wide_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import _HeadLogits

    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    owner.beam.state.beam_width = 1024
    owner.beam.workspace = SimpleNamespace(flash_logits=None)
    layout = (torch.empty((8, 16), dtype=torch.float16), object())
    shared = torch.ones((1024, 16), dtype=torch.float16)
    owner._head_layout = layout
    owner._head_slice_request = stages.SLICE_AUTO
    owner._head_buffers = _HeadLogits(layout, torch.device("cpu"), wide_logits=shared)
    owner._flash_temperature_ok = True
    owner.gr_settings.topk_select = "flash_wide"
    full_buffer = owner._head_buffers.full_buffer
    owner._head_buffers.full_buffer = Mock(side_effect=full_buffer)
    previous = SimpleNamespace(beam_params=SimpleNamespace(temperature=0.0))

    owner._warmup_candidates(previous)
    logits = [call.args[0] for call in mocks.topk.call_args_list]
    assert [tuple(t.shape) for t in logits] == [(1, 16), (1024, 16), (1024, 16)]
    assert logits[1].data_ptr() == shared.data_ptr()
    assert logits[2].data_ptr() == shared.data_ptr()
    assert not bool(shared.any())
    assert owner._head_buffers.full is None
    assert owner._head_buffers.full_buffer.call_args_list == [((1024,), {})]

    shared.fill_(1)
    owner._warmup_candidates(previous, launch=False)
    assert owner._head_buffers.full_buffer.call_args_list == [((1024,), {}), ((1024,), {})]
    assert not bool(shared.any())


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_reuses_reserved_workspace_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = _fake_warmup_owner()
    _patch_warmup_stages(monkeypatch)
    captured: list[tuple[tuple[torch.Tensor, ...], bool]] = []

    def record_prefill(candidates: tuple[torch.Tensor, ...] | None = None) -> None:
        assert candidates is not None
        captured.append((candidates, True))

    def record_decode(step: int, candidates: tuple[torch.Tensor, ...] | None = None) -> None:
        assert candidates is not None
        captured.append((candidates, False))

    runner = owner.beam.runners[0]
    runner.state_index = 0
    runner._warmup_prefill = record_prefill
    runner._warmup_decode_step = record_decode
    owner.warmup_postprocess()
    expected_storage = {
        base.untyped_storage().data_ptr() for base in (owner.tokens, owner.scores, owner.valid)
    }
    assert len(captured) == 3
    for candidates, prefill in captured:
        assert candidates is not None
        assert {tensor.untyped_storage().data_ptr() for tensor in candidates} == expected_storage
        rows = 1 if prefill else 4
        assert all(tuple(tensor.shape) == (rows, 4) for tensor in candidates)
    assert captured[0][0][0][0].tolist() == list(range(4))
    assert bool(captured[1][0][2].all())


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_candidates_follow_configured_width_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    owner.gr_settings = SimpleNamespace(
        topk_select="i64",
        topk_keep=8,
        result_width=None,
        beam_width=(512, 1024),
        candidate_width=(512, 1024),
    )
    owner.beam.state.beam_width = 1024
    owner.temperatures = torch.zeros(1024, dtype=torch.float32)
    owner.counts = torch.zeros(1024, dtype=torch.int32)
    previous = SimpleNamespace(beam_params=SimpleNamespace(temperature=0.0))
    owner._warmup_candidates(previous)
    calls = mocks.topk.call_args_list
    assert [
        (tuple(call.args[0].shape), call.args[2], tuple(call.args[4].shape)) for call in calls
    ] == [((1, 16), 512, (1, 512)), ((512, 16), 1024, (512, 1024))]

    owner2 = _fake_warmup_owner()
    mocks2 = _patch_warmup_stages(monkeypatch)
    owner2.gr_settings = owner.gr_settings
    owner2.beam.state.beam_width = 1024
    owner2._head_slice_request = stages.SLICE_AUTO
    owner2._flash_temperature_ok = True
    owner2._head_layout = (torch.empty((8, 16), dtype=torch.float16), object())
    allocated: list[tuple[int, ...]] = []
    original_zeros = torch.zeros

    def record_zeros(*args: Any, **kwargs: Any) -> torch.Tensor:
        tensor = original_zeros(*args, **kwargs)
        allocated.append(tuple(tensor.shape))
        return tensor

    monkeypatch.setattr(stages.torch, "zeros", record_zeros)
    owner2._warmup_candidates(previous, launch=False)
    assert (512, 64) in allocated
    mocks2.topk.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_profile_dynamic_candidates_allocate_with_logits_before_scratch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    _patch_warmup_stages(monkeypatch)
    owner.gr_settings = SimpleNamespace(
        topk_select="i64",
        topk_keep=8,
        result_width=None,
        beam_width=(512, 512, 512),
        candidate_width=(512, 512, 256),
    )
    owner.beam.state.beam_width = 512
    owner.beam.state.max_new_tokens = 3
    owner.temperatures = torch.zeros(512, dtype=torch.float32)
    owner.counts = torch.zeros(512, dtype=torch.int32)
    events: list[tuple[str, object]] = []
    original_zeros = torch.zeros

    def record_zeros(*args: Any, **kwargs: Any) -> torch.Tensor:
        tensor = original_zeros(*args, **kwargs)
        events.append(("logits", tuple(tensor.shape)))
        return tensor

    monkeypatch.setattr(stages.torch, "zeros", record_zeros)
    original_candidates = stages.GPUBeamStageRunner._profile_dynamic_candidates

    def record_candidates(
        self: Any,
        rows: int,
        top_k: int,
        device: torch.device,
        cache: Any,
    ) -> None:
        events.append(("candidates", (rows, top_k)))
        original_candidates(self, rows, top_k, device, cache)

    monkeypatch.setattr(stages.GPUBeamStageRunner, "_profile_dynamic_candidates", record_candidates)
    original_scratch = stages.GPUBeamStageRunner._unconstrained_scratch

    def record_scratch(self: Any, top_k: int, vocab_size: int, device: torch.device) -> Any:
        events.append(("scratch", top_k))
        return original_scratch(self, top_k, vocab_size, device)

    monkeypatch.setattr(stages.GPUBeamStageRunner, "_unconstrained_scratch", record_scratch)
    previous = SimpleNamespace(beam_params=SimpleNamespace(temperature=0.0))
    owner._warmup_candidates(previous, launch=False)
    k256 = events.index(("scratch", 256))
    assert events[k256 - 2] == ("logits", (512, 64))
    assert events[k256 - 1] == ("candidates", (512, 256))
    assert ("candidates", (512, 512)) in events[:k256]
    assert ("candidates", (1, 512)) in events[:k256]


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_logits_preserve_native_padded_stride(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    previous = SimpleNamespace(beam_params=SimpleNamespace(temperature=0.0))
    owner._warmup_candidates(previous)
    logits = [call.args[0] for call in mocks.topk.call_args_list]
    assert [tuple(tensor.shape) for tensor in logits] == [(1, 16), (4, 16)]
    assert [tensor.stride(0) for tensor in logits] == [64, 64]


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_final_output_covers_general_parent_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    order: list[str] = []
    fixed = SimpleNamespace(
        layout=SimpleNamespace(fixed_columns=True),
        warmup=Mock(side_effect=lambda _owner: order.append("fixed")),
    )
    general = SimpleNamespace(
        layout=SimpleNamespace(fixed_columns=False),
        warmup=Mock(side_effect=lambda _owner: order.append("general")),
    )
    mocks.final.side_effect = [fixed, general]
    owner.beam.warmup_reset = Mock(side_effect=lambda: order.append("reset"))
    owner.warmup_postprocess()
    assert order[-3:] == ["fixed", "general", "reset"]
    calls = mocks.final.call_args_list
    assert len(calls) == 2
    assert [call.args[3].include_parent_beam_indices for call in calls] == [False, True]
    fixed.warmup.assert_called_once_with(owner)
    general.warmup.assert_called_once_with(owner)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("capacity,expected_calls", [(10, 2), (12, 1)])  # type: ignore[misc]
def test_warmup_warms_zero_length_penalty_raw_score_rows(
    monkeypatch: pytest.MonkeyPatch, capacity: int, expected_calls: int
) -> None:
    from vllm_gr.v1.beam.batch_contracts import BeamBatchParams

    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    owner.bindings = (object(), object())
    owner.beam.runners = (Mock(), Mock())
    owner.temperatures = torch.zeros(8, dtype=torch.float32)
    owner.prefixes = torch.zeros((8, 3), dtype=torch.int32)
    owner.tokens = torch.zeros((8, 4), dtype=torch.int32)
    owner.scores = torch.zeros((8, 4), dtype=torch.float32)
    owner.valid = torch.ones((8, 4), dtype=torch.bool)
    owner.counts = torch.zeros(8, dtype=torch.int32)
    owner.previous.beam_params = BeamBatchParams(4, 3, 0.0, (), True)
    owner.beam.state.completed_capacity = capacity
    owner.beam.state.completed_scores = torch.zeros((2, capacity), dtype=torch.float32)
    output = SimpleNamespace(layout=SimpleNamespace(fixed_columns=False), warmup=Mock())
    mocks.final.return_value = output
    owner.warmup_postprocess()
    calls = mocks.final.call_args_list
    assert len(calls) == expected_calls
    assert calls[0].args[2] is owner.previous.beam_params
    assert output.warmup.call_count == expected_calls
    if expected_calls == 2:
        assert calls[1].args[2].length_penalty == 0.0
        assert calls[1].args[3].include_parent_beam_indices is True


@pytest.mark.l1  # type: ignore[misc]
def test_profile_final_output_covers_general_parent_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    fixed = SimpleNamespace(layout=SimpleNamespace(fixed_columns=True))
    general = SimpleNamespace(layout=SimpleNamespace(fixed_columns=False))
    mocks.final.side_effect = [fixed, general]
    owner.profile_final_output_scratch()
    calls = mocks.final.call_args_list
    assert len(calls) == 2
    assert [call.args[3].include_parent_beam_indices for call in calls] == [False, True]
    mocks.topk.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_warms_regular_flash_non_unit_prefill_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    owner.gr_settings = SimpleNamespace(topk_select="flash", topk_keep=8, result_width=None)
    mocks.allocate.return_value = SimpleNamespace(
        top_k=4, vocab_size=16, select="flash", flash_logits=torch.empty((8, 16))
    )
    previous = SimpleNamespace(beam_params=SimpleNamespace(temperature=0.0))
    owner._warmup_candidates(previous)
    prefill_calls = [call for call in mocks.topk.call_args_list if call.args[0].shape[0] == 1]
    assert len(prefill_calls) == 2
    assert prefill_calls[0].kwargs == {"unit_temperature": True, "allow_scaled_flash": True}
    assert prefill_calls[1].kwargs == {"unit_temperature": False, "allow_scaled_flash": True}


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_decode_bind_uses_configured_width_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.beam.batch_contracts import BeamBatchParams, BeamOutputOptions
    from vllm_gr.v1.beam.dispatch import GRDeviceStateRef, GRStageKind, GRStageMetadata
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.worker.cuda.gr_inputs import PreparedGRInputs

    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    owner.gr_settings = SimpleNamespace(
        topk_select="i64",
        topk_keep=8,
        result_width=None,
        beam_width=(64, 128, 128),
        candidate_width=(64, 128, 128),
    )
    owner.beam.state.beam_width = 128
    owner.beam.state.max_new_tokens = 3
    params = BeamBatchParams(128, 3, 0.0, (), True)
    metadata = GRStageMetadata(
        "s",
        0,
        1,
        GRStageKind.DECODE,
        0,
        True,
        GRDeviceStateRef("s", 0),
        GRDeviceStateRef("s", 1),
        params,
        BeamOutputOptions(128, True, True, True),
        num_prompt_tokens=1,
        request_ids=("s",),
        num_prompt_tokens_by_request=(1,),
    )
    view = BeamBatchExecutionView.from_stage_metadata(metadata)
    owner.prepared = PreparedGRInputs(metadata, (object(),), 0, {}, view)
    owner.warmup_postprocess()
    widths = [
        BeamBatchExecutionView.from_stage_metadata(call.args[0].metadata).input_width
        for call in mocks.bind.call_args_list
    ]
    steps = [call.kwargs["decode_step"] for call in mocks.bind.call_args_list]
    assert widths == [64, 128, 64, 128]
    assert steps == [0, 0, 1, 1]


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_decode_bind_includes_beam_graph_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.beam.batch_contracts import BeamBatchParams, BeamOutputOptions
    from vllm_gr.v1.beam.dispatch import GRDeviceStateRef, GRStageKind, GRStageMetadata
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.worker.cuda.gr_inputs import PreparedGRInputs

    owner = _fake_warmup_owner()
    mocks = _patch_warmup_stages(monkeypatch)
    owner.worker.vllm_config = SimpleNamespace(
        _vllm_gr_parsed_config=SimpleNamespace(beam_graph_widths=(4, 8))
    )
    owner.beam.state.beam_width = 16
    owner.beam.state.max_new_tokens = 3
    owner.temperatures = torch.zeros(16, dtype=torch.float32)
    owner.counts = torch.zeros(16, dtype=torch.int32)
    params = BeamBatchParams(16, 3, 0.0, (), True)
    metadata = GRStageMetadata(
        "s",
        0,
        1,
        GRStageKind.DECODE,
        0,
        True,
        GRDeviceStateRef("s", 0),
        GRDeviceStateRef("s", 1),
        params,
        BeamOutputOptions(16, True, True, True),
        num_prompt_tokens=1,
        request_ids=("s",),
        num_prompt_tokens_by_request=(1,),
    )
    view = BeamBatchExecutionView.from_stage_metadata(metadata)
    owner.prepared = PreparedGRInputs(metadata, (object(),), 0, {}, view)
    owner.warmup_postprocess()
    widths = [
        BeamBatchExecutionView.from_stage_metadata(call.args[0].metadata).input_width
        for call in mocks.bind.call_args_list
    ]
    steps = [call.kwargs["decode_step"] for call in mocks.bind.call_args_list]
    assert widths == [4, 8, 16, 4, 8, 16]
    assert steps == [0, 0, 0, 1, 1, 1]


@pytest.mark.l1  # type: ignore[misc]
def test_warmup_warms_flash_wide_sliced_fallback_without_second_full_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import _HeadLogits

    def setup_owner(mocks: SimpleNamespace) -> Any:
        owner = _fake_warmup_owner()
        owner.gr_settings = SimpleNamespace(
            topk_select="flash_wide", topk_keep=8, result_width=None
        )
        owner.beam.state.beam_width = 1024
        owner.temperatures = torch.zeros(1024, dtype=torch.float32)
        owner.counts = torch.zeros(1024, dtype=torch.int32)
        layout = (torch.empty((8, 16), dtype=torch.float16), object())
        shared = torch.ones((1024, 16), dtype=torch.float16)
        owner._head_layout = layout
        owner._head_slice_request = stages.SLICE_AUTO
        owner._head_buffers = _HeadLogits(layout, torch.device("cpu"), wide_logits=shared)
        owner._flash_temperature_ok = True
        owner.head_slice_cols = Mock(
            side_effect=lambda rows, *, flash_temperature_ok=None: 0
            if flash_temperature_ok is None
            else 16
        )
        return owner, shared

    owner, shared = setup_owner(SimpleNamespace())
    mocks = _patch_warmup_stages(monkeypatch)
    owner._select_from_hidden_slices = Mock()
    previous = SimpleNamespace(beam_params=SimpleNamespace(temperature=0.0))
    owner._warmup_candidates(previous)
    logits = [call.args[0] for call in mocks.topk.call_args_list]
    assert [tuple(tensor.shape) for tensor in logits] == [(1, 16), (1024, 16)]
    assert logits[1].data_ptr() == shared.data_ptr()
    assert owner._head_buffers.full is None
    assert owner._head_buffers._wide_logits is shared
    owner._select_from_hidden_slices.assert_called_once()
    call = owner._select_from_hidden_slices.call_args
    assert call.args[1] == 1024
    assert call.args[2] == 4
    assert call.kwargs["flash_enabled"] is False
    assert owner._active_slice_cols == 0

    owner2, shared2 = setup_owner(SimpleNamespace())
    mocks2 = _patch_warmup_stages(monkeypatch)
    owner2._head_buffers.slice_buffer = Mock(return_value=object())
    owner2._warmup_candidates(previous, launch=False)
    mocks2.topk.assert_not_called()
    owner2._head_buffers.slice_buffer.assert_called_once_with(1024, 16)
    assert owner2._head_buffers._wide_logits is shared2
    assert owner2._head_buffers.full is None
