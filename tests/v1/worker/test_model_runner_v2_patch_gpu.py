# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Core contracts for ModelRunner V2 GPU wrappers."""

import os
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, call

import pytest

from tests.helpers.gr_config import (
    table_constraint,
    update_worker_config,
    worker_config,
)
from vllm_gr.config import GRConfig
from vllm_gr.config.models import DeploymentOptions
from vllm_gr.v1.worker import gr_gc as _gc_runtime
from vllm_gr.v1.worker import model_runner_contracts as _patch_contracts
from vllm_gr.v1.worker.cuda.v2 import gpu_model_runner_v2_patch as v2
from vllm_gr.v1.worker.cuda.v2 import gpu_model_runner_v2_resources as resources
from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import get_v2_runtime


def test_sample_tokens_v2_plain_fallback_is_pure_native() -> None:
    """Without a pending stage runner, sample_tokens_v2 is a pure native
    pass-through (no legacy beam-result attach — LEGACY frames are gone)."""
    out = SimpleNamespace()
    calls: list[Any] = []

    def native(self: Any, grammar_output: Any) -> Any:
        calls.append(grammar_output)
        return out

    wrapped = v2.make_patched_sample_tokens_v2(native)
    assert getattr(wrapped, _patch_contracts._WORKER_V2_SAMPLE_TOKENS_PATCH_MARKER, False)
    assert v2.make_patched_sample_tokens_v2(wrapped) is wrapped

    runner = SimpleNamespace()  # no _gr_gpu_stage_runner
    assert wrapped(runner, None) is out
    assert calls == [None]


def test_sample_tokens_v2_stage_bypass() -> None:
    """A pending stage runner takes over sample_tokens entirely."""
    sampled = SimpleNamespace()
    stage_runner = SimpleNamespace(pending=object(), sample=lambda g: sampled)

    def native(self: Any, grammar_output: Any) -> Any:
        raise AssertionError("native sample_tokens must not run with a pending stage")

    wrapped = v2.make_patched_sample_tokens_v2(native)
    runner = SimpleNamespace(_gr_gpu_stage_runner=stage_runner)
    assert wrapped(runner, None) is sampled


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("value", [None, "0", "true"])  # type: ignore[misc]
def test_cuda_runner_default_ignores_retired_environment(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    import vllm_gr.platforms as table
    from tests.helpers.cuda_platform import CudaGRPlatform
    from vllm_gr.engine.startup import configure_model_runner_default

    monkeypatch.setattr(table, "get_current_gr_platform", lambda **_: CudaGRPlatform())
    if value is None:
        monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", value)
    configure_model_runner_default()
    assert os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == value


@pytest.mark.parametrize(  # type: ignore[misc]
    "beam_enabled,failure", [(False, None), (True, None), (False, "native"), (True, "decode")]
)
def test_capture_order_and_failure_propagation(
    monkeypatch: pytest.MonkeyPatch, beam_enabled: bool, failure: str | None
) -> None:
    from vllm_gr.v1.attention.backends import beam_prefix_calibrate
    from vllm_gr.v1.worker.cuda.v2 import gpu_prefill_graph_runner_v2 as prefill

    worker = SimpleNamespace(
        vllm_config=worker_config(GRConfig(beam_max_width=4 if beam_enabled else None)),
        cudagraph_manager=None,
    )
    events = Mock()
    events.native.return_value = 17
    monkeypatch.setattr(resources, "startup_decode_batches", lambda _: (1,))
    monkeypatch.setattr(beam_prefix_calibrate, "ensure_prefix_calibration", events.calibrate)
    monkeypatch.setattr(prefill, "install_prefill_graph_manager_v2", events.plan)
    monkeypatch.setattr(v2.torch.accelerator, "get_memory_info", lambda: (4096, 8192))
    monkeypatch.setattr(_gc_runtime, "freeze_gc_after_graph_capture", events.freeze)
    expected = [call.native(worker)]
    if beam_enabled:
        expected = [call.plan(worker), call.calibrate(worker), *expected]
        expected.append(call.decode(worker, True, profile_only=False))

    def native(runner: Any) -> int:
        return cast(int, events.native(runner))

    worker.capture_gr_startup = lambda fallback, *, profile_only: events.decode(
        worker, fallback, profile_only=profile_only
    )
    wrapped = v2.make_patched_capture_model_v2(native)
    if failure:
        error = RuntimeError("operation not supported when stream is capturing")
        getattr(events, failure).side_effect = error
        with pytest.raises(RuntimeError) as raised:
            wrapped(worker)
        assert raised.value is error
    else:
        assert wrapped(worker) == 17
        expected.append(call.freeze(worker))
    assert events.mock_calls == expected
    if beam_enabled:
        assert not get_v2_runtime(worker).capture_failed


@pytest.mark.l1  # type: ignore[misc]
def test_repeated_capture_preserves_published_decode_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.attention.backends import beam_prefix_calibrate
    from vllm_gr.v1.worker import gr_startup
    from vllm_gr.v1.worker.cuda import stage_capture
    from vllm_gr.v1.worker.cuda.v2 import gpu_prefill_graph_runner_v2 as prefill
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    worker = SimpleNamespace(
        device="cuda",
        vllm_config=worker_config(
            GRConfig(beam_max_width=4, deployment=DeploymentOptions(beam_batch_sizes=(1,))),
            SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=1)),
        ),
        cudagraph_manager=object(),
    )
    reason = "Decode capture refused"

    def refuse(runner: Any, batch: int, **kwargs: Any) -> str:
        assert runner is worker
        runner._gr_gpu_stage_runner = SimpleNamespace(closed=True, hooks=CudaStageHooksV2(worker))
        return reason

    capture = Mock(side_effect=refuse)
    monkeypatch.setattr(gr_startup, "_capture_enabled", Mock(return_value=True))
    monkeypatch.setattr(stage_capture, "_capture_batch", capture)
    monkeypatch.setattr(beam_prefix_calibrate, "ensure_prefix_calibration", Mock())
    monkeypatch.setattr(prefill, "install_prefill_graph_manager_v2", Mock())
    monkeypatch.setattr(_gc_runtime, "freeze_gc_after_graph_capture", Mock())
    monkeypatch.setattr(v2.torch.accelerator, "get_memory_info", lambda: (8192, 16384))

    def native(runner: Any) -> int:
        return 17

    worker.capture_gr_startup = (
        lambda fallback, *, profile_only: resources.capture_multibatch_forward(
            worker, allow_eager_fallback=fallback, profile_only=profile_only
        )
    )

    wrapped = v2.make_patched_capture_model_v2(native)
    for _ in range(2):
        assert wrapped(worker) == 17
        runtime = get_v2_runtime(worker)
        assert runtime.startup_failures == {1: reason}
        assert runtime.capture_failed
        assert runtime.capture_error == reason

    capture.assert_called_once_with(
        worker,
        1,
        hooks_type=CudaStageHooksV2,
        allow_eager_fallback=True,
        selection_capture_rows={},
    )


def test_stage_hooks_require_native_prefill_output_and_scheduler_kv() -> None:
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    hooks = CudaStageHooksV2(SimpleNamespace())
    with pytest.raises(RuntimeError, match="hidden states"):
        hooks.prefill_logits(lambda worker, scheduled: object(), object())
    with pytest.raises(RuntimeError, match="kv_blocks"):
        hooks.decode_block_ids("session")


@pytest.mark.parametrize("gr_plan", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("profile_only", [False, True])  # type: ignore[misc]
def test_profile_capture_includes_decode_without_freezing(
    monkeypatch: pytest.MonkeyPatch, gr_plan: bool, profile_only: bool
) -> None:
    from vllm_gr.v1.worker.cuda.v2 import gpu_prefill_graph_runner_v2 as prefill

    monkeypatch.setattr(resources, "startup_decode_batches", lambda _: ())
    manager = (
        prefill.GRPrefillCudaGraphManager.__new__(prefill.GRPrefillCudaGraphManager)
        if gr_plan
        else SimpleNamespace()
    )
    manager._max_full_descs_to_capture = 2
    samples: list[int] = []
    manager._capture_mem_samples = samples
    worker = SimpleNamespace(
        vllm_config=worker_config(GRConfig(beam_max_width=128)),
        cudagraph_manager=manager,
    )

    native = Mock(return_value=4096)
    setattr(native, v2._WORKER_V2_GRAPH_PATCH_MARKER, False)
    install = Mock()
    decode = Mock()
    freeze = Mock()
    monkeypatch.setattr(prefill, "install_prefill_graph_manager_v2", install)
    monkeypatch.setattr(_gc_runtime, "freeze_gc_after_graph_capture", freeze)
    memory = iter((8192, 7168))
    monkeypatch.setattr(v2.torch.accelerator, "get_memory_info", lambda: (next(memory), 16384))
    worker.capture_gr_startup = lambda fallback, *, profile_only: decode(
        worker, fallback, profile_only=profile_only
    )
    assert v2.make_patched_capture_model_v2(native)(worker, profile_only=profile_only) == 5120
    native.assert_called_once_with(worker, profile_only=profile_only)
    install.assert_called_once_with(worker)
    decode.assert_called_once_with(worker, True, profile_only=profile_only)
    if profile_only:
        freeze.assert_not_called()
    else:
        freeze.assert_called_once_with(worker)
    measure_all = profile_only and gr_plan
    assert manager._max_full_descs_to_capture == (None if measure_all else 2)
    assert manager._capture_mem_samples is (None if measure_all else samples)
    assert samples == []  # The native profiler must not extrapolate a full measurement.


@pytest.mark.l1  # type: ignore[misc]
def test_profile_decode_failure_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.v1.worker.cuda.v2 import gpu_prefill_graph_runner_v2 as prefill

    worker = SimpleNamespace(
        vllm_config=worker_config(GRConfig(beam_max_width=128)),
        cudagraph_manager=object(),
    )
    error = RuntimeError("Decode capture failed")
    monkeypatch.setattr(resources, "startup_decode_batches", lambda _: ())
    native = Mock(return_value=4096)
    setattr(native, v2._WORKER_V2_GRAPH_PATCH_MARKER, False)
    install, freeze = Mock(), Mock()

    def capture(runner: Any, allow_eager_fallback: bool, *, profile_only: bool) -> bool:
        assert runner is worker
        assert allow_eager_fallback
        assert profile_only
        raise error

    monkeypatch.setattr(prefill, "install_prefill_graph_manager_v2", install)
    monkeypatch.setattr(v2.torch.accelerator, "get_memory_info", lambda: (8192, 16384))
    monkeypatch.setattr(_gc_runtime, "freeze_gc_after_graph_capture", freeze)

    worker.capture_gr_startup = lambda fallback, *, profile_only: capture(
        worker, fallback, profile_only=profile_only
    )
    with pytest.raises(RuntimeError) as caught:
        v2.make_patched_capture_model_v2(native)(worker, profile_only=True)
    assert caught.value is error
    native.assert_called_once_with(worker, profile_only=True)
    install.assert_called_once_with(worker)
    freeze.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    "failure,decode_only,replay_radix",
    [
        (False, False, None),
        (False, True, None),
        (True, False, None),
        (True, True, None),
        (False, False, True),
        (False, False, False),
    ],
)
def test_native_profiler_uses_gr_plan_and_cleans_temporary_decode(
    monkeypatch: pytest.MonkeyPatch, failure: bool, decode_only: bool, replay_radix: bool | None
) -> None:
    from contextlib import nullcontext

    import torch
    from vllm.config import CUDAGraphMode as Mode
    from vllm.v1.worker.gpu import cudagraph_utils as native

    from vllm_gr.v1.worker.cuda.beam_search_runner import BeamSearchRunner
    from vllm_gr.v1.worker.cuda.beam_selection_graph import (
        BeamSelectionGraph,
    )
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspaceKey,
        BeamPostprocessWorkspacePool,
    )
    from vllm_gr.v1.worker.cuda.v2 import gpu_prefill_graph_runner_v2 as prefill
    from vllm_gr.v1.worker.cuda.v2.model_runner import CudaGRModelRunnerV2

    mib = 1 << 20
    manager = SimpleNamespace(
        needs_capture=lambda: not decode_only,
        use_breakable_cg=False,
        _capture_descs={} if decode_only else {Mode.FULL: list(range(7))},
    )
    worker = cast(Any, CudaGRModelRunnerV2.__new__(CudaGRModelRunnerV2))
    worker.vllm_config = worker_config(
        GRConfig(
            beam_max_width=128,
            beam_max_decode_steps=3,
            beam_worker_decision=True,
            beam_graph_enabled=True,
            constraint=table_constraint(),
        ),
        SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=True, max_num_seqs=4)),
    )
    worker.model_config = SimpleNamespace(enforce_eager=False)
    worker.model_state = SimpleNamespace(supports_mm_inputs=False)
    worker.compilation_config = SimpleNamespace(cudagraph_mode=Mode.FULL)
    worker.speculator = None
    graph = Mock()
    events: list[str] = []
    scores = torch.empty(1, 128, 128)
    scratch = object()
    workspace = SimpleNamespace(
        key=BeamPostprocessWorkspaceKey(128, 128, torch.float16),
        radix_scratch=scratch,
        selection_scratch=object(),
        auto_group=replay_radix is not None,
        eager_radix=not replay_radix,
        graph_radix=None,
        selection_graphs={},
        topk_scores=scores,
        execution_owner=None,
    )
    pool_workspaces = BeamPostprocessWorkspacePool()
    pool_workspaces.add(workspace)
    worker._beam_postprocess_workspaces = pool_workspaces
    selection = cast(Any, BeamSearchRunner.__new__(BeamSearchRunner))
    selection.workspace = workspace
    selection.workspace_index = 0
    selection._scratch = {
        "parent_scores": torch.empty(1, 128),
        "selection_mask": torch.empty(1, 128 * 128, dtype=torch.bool),
    }
    profiling_graph, serving_graph = object(), object()
    calibrate = Mock(return_value=(replay_radix, profiling_graph))
    monkeypatch.setattr("vllm_gr.v1.worker.cuda.beam_search_runner.calibrate_group", calibrate)
    capture_selection = Mock(return_value=serving_graph)
    if replay_radix is None:
        capture_selection.side_effect = [profiling_graph, serving_graph]
    monkeypatch.setattr(BeamSelectionGraph, "capture", capture_selection)

    def install(runner: Any) -> None:
        assert runner.cudagraph_manager is not manager
        runner.cudagraph_manager = manager

    def init(runner: Any, config: Any, *, is_profiling: bool) -> None:
        assert is_profiling
        runner.cudagraph_manager = object()

    def capture(*, profile_only: bool) -> int:
        assert profile_only
        assert manager._max_full_descs_to_capture == 2
        assert manager.pool == native.current_platform.get_global_graph_pool()
        if not decode_only:
            manager._capture_mem_samples.extend([10 * mib, 2 * mib])
        worker._beam_decode_graph = graph
        selection.capture_selection()
        assert workspace.selection_graphs[0] is profiling_graph
        from threading import Lock

        worker._gr_gpu_stage_runner = SimpleNamespace(
            closed=True,
            pending=None,
            control_busy=[],
            control_lock=Lock(),
            terminal_cleanup_pending=False,
        )
        get_v2_runtime(worker).inputs = object()
        worker._beam_context = object()
        events.append("capture")
        if failure:
            raise RuntimeError("capture failure")
        return (20 if decode_only else 32) * mib

    def teardown(runner: Any) -> None:
        events.append("native teardown")
        runner.cudagraph_manager = None

    worker.capture_model = capture
    monkeypatch.setattr(prefill, "install_prefill_graph_manager_v2", install)
    monkeypatch.setattr(native, "set_current_vllm_config", lambda config: nullcontext())
    monkeypatch.setattr(
        native,
        "_init_minimal_kv_cache_for_profiling",
        lambda r: v2.make_patched_initialize_kv_cache_v2(init)(r, object(), is_profiling=True),
    )
    monkeypatch.setattr(native, "_teardown_profiling_state", teardown)
    monkeypatch.setattr(native.current_platform, "graph_pool_handle", lambda: (123, 456))
    monkeypatch.setattr(v2.torch.accelerator, "empty_cache", lambda: None)
    pool = type(native.current_platform)._global_graph_pool
    # Profiling retires temporary graph resources, but serving reuses the loaded model.
    processor = SimpleNamespace(_gr_vocab_slice=(13, 128))
    worker._gr_vocab_slice_processors = (processor,)
    profile = v2.make_patched_profile_cudagraph_memory_v2(native.profile_cudagraph_memory)
    if failure:
        with pytest.raises(RuntimeError, match="capture failure"):
            profile(worker)
    else:
        # Decode/fixed state is measured even when there are no native graphs.
        # The mixed case also extrapolates the plan's seven FULL captures.
        assert profile(worker) == (20 if decode_only else 20 + 10 + 6 * 2) * mib
    assert events == ["capture", "native teardown"]
    assert worker._gr_vocab_slice_processors == (processor,)
    assert processor._gr_vocab_slice == (13, 128)
    assert type(native.current_platform)._global_graph_pool == pool
    assert worker.cudagraph_manager is None and worker._beam_decode_graph is None
    assert not any(
        hasattr(worker, n)
        for n in (
            "_gr_gpu_stage_runner",
            "_gr_v2_runtime",
            "_beam_context",
        )
    )
    graph.uninstall.assert_called_once()
    graph.clear.assert_called_once()
    assert workspace.selection_graphs == {}
    assert workspace.topk_scores is scores and workspace.radix_scratch is scratch
    assert worker._beam_postprocess_workspaces is pool_workspaces
    assert workspace.graph_radix is replay_radix
    assert capture_selection.call_count == int(replay_radix is None)
    selection.capture_selection()
    assert calibrate.call_count == int(replay_radix is not None)
    assert capture_selection.call_count == 1 + int(replay_radix is None)
    expected = workspace.selection_scratch if replay_radix is False else scratch
    assert capture_selection.call_args.args[-1] is expected
    assert workspace.eager_radix is not replay_radix
    assert workspace.selection_graphs[0] is serving_graph


def test_profile_rejects_bound_runtime_and_preserves_non_beam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = SimpleNamespace(
        vllm_config=worker_config(GRConfig(beam_max_width=128)),
        _beam_decode_graph=object(),
    )
    original = Mock(return_value=42)
    setattr(original, v2._WORKER_V2_PROFILE_PATCH_MARKER, False)
    profile = v2.make_patched_profile_cudagraph_memory_v2(original)
    with pytest.raises(RuntimeError, match="unbound GR runtime"):
        profile(worker)
    original.assert_not_called()
    update_worker_config(worker, beam_max_width=None)
    assert profile(worker) == 42
    original.assert_called_once_with(worker)


pytestmark = pytest.mark.cpu_test
