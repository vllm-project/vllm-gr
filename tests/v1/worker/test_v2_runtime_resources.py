# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""V2 runtime generations and lifecycle cleanup preconditions."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import GPUBeamStageRunner
from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
    close_v2_model_runtime,
    close_v2_runtime,
    get_v2_runtime,
)
from vllm_gr.v1.worker.model_runner_patch import (
    make_load_model_with_constraint_backend,
    make_shutdown_with_constraint_backend,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class _StageOwner(SimpleNamespace):
    pass


def _owner(**changes: Any) -> SimpleNamespace:
    return _StageOwner(
        **dict(
            closed=True,
            pending=None,
            control_busy=[False],
            control_lock=Lock(),
            terminal_cleanup_pending=False,
        )
        | changes
    )


def _worker() -> SimpleNamespace:
    graph = SimpleNamespace(uninstall=Mock(), clear=Mock())
    worker = SimpleNamespace(
        _beam_decode_graph=graph,
        _gr_gpu_stage_runner=_owner(),
        model=SimpleNamespace(modules=Mock(return_value=[])),
        constraint_backend=SimpleNamespace(close=Mock()),
    )
    runtime = get_v2_runtime(worker)
    runtime.startup_failures = {2: "startup refused"}
    runtime.runtime_failures[(1, 4)] = "runtime refused"
    runtime.capture_failed = True
    return worker


@pytest.mark.parametrize(  # type: ignore[misc]
    "borrower",
    ["active", "pending", "control", "cached", "retirement", "context", "registry", "workspace"],
)
@pytest.mark.parametrize("operation", ["close", "load", "shutdown"])  # type: ignore[misc]
def test_live_borrower_prevents_all_teardown(borrower: str, operation: str) -> None:
    worker = _worker()
    runtime, graph, backend = (
        worker._gr_v2_runtime,
        worker._beam_decode_graph,
        worker.constraint_backend,
    )
    if borrower == "active":
        worker._gr_gpu_stage_runner.closed = False
    elif borrower == "pending":
        worker._gr_gpu_stage_runner.pending = object()
    elif borrower == "control":
        worker._gr_gpu_stage_runner.control_busy = [True]
    elif borrower == "cached":
        worker._gr_gpu_stage_runner_cache = {2: _owner(closed=False)}
    elif borrower == "retirement":
        worker._gr_retirement_output = SimpleNamespace(owner=_owner(), _output=None)
    elif borrower == "context":
        worker._beam_context = SimpleNamespace(_gr_execution_owner=object())
    elif borrower == "registry":
        worker._beam_context = SimpleNamespace(registry=SimpleNamespace(num_active_sessions=1))
    elif borrower == "workspace":
        worker._beam_postprocess_workspaces = SimpleNamespace(
            keys=(1,), require=lambda key: SimpleNamespace(execution_owner=object())
        )
    native = Mock()

    def original(runner: Any) -> None:
        native(runner)

    run = (
        close_v2_runtime
        if operation == "close"
        else make_load_model_with_constraint_backend(original, close_runtime=close_v2_runtime)
        if operation == "load"
        else make_shutdown_with_constraint_backend(original, close_runtime=close_v2_runtime)
    )
    with pytest.raises(RuntimeError, match="V2 runtime cleanup requires"):
        run(worker)
    assert worker._gr_v2_runtime is runtime
    assert worker._beam_decode_graph is graph
    assert worker.constraint_backend is backend
    graph.uninstall.assert_not_called()
    graph.clear.assert_not_called()
    backend.close.assert_not_called()
    worker.model.modules.assert_not_called()
    native.assert_not_called()


@pytest.mark.parametrize("native_fails", [False, True])  # type: ignore[misc]
def test_terminal_native_cleanup_must_finish_before_teardown(
    monkeypatch: pytest.MonkeyPatch, native_fails: bool
) -> None:
    worker = _worker()
    graph = worker._beam_decode_graph
    owner = object.__new__(GPUBeamStageRunner)
    binding = SimpleNamespace(native_request_id="request-0")
    context = SimpleNamespace(_gr_execution_owner=owner)
    selection_graph = object()
    workspace = SimpleNamespace(execution_owner=owner, radix_graphs={0: selection_graph})
    owner.worker = worker
    owner.bindings = (binding,)
    owner.binding = binding
    owner.beam = SimpleNamespace(
        session=SimpleNamespace(context=context),
        state=SimpleNamespace(device="cuda"),
        workspace=workspace,
        end_session=Mock(),
    )
    owner.pending = None
    owner.control_busy = [False]
    owner.control_lock = Lock()
    owner.closed = False
    owner.onela = object()
    owner.terminal_release_requested = True
    owner.terminal_cleanup_pending = False
    owner.final_output = Mock()
    owner.last_work = Mock()
    worker._gr_gpu_stage_runner = owner
    worker._beam_sessions = {binding.native_request_id: object()}
    worker._beam_context = context
    worker._beam_postprocess_workspaces = SimpleNamespace(
        keys=(1,), require=Mock(return_value=workspace)
    )
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())

    entered, resume = Event(), Event()

    def consume_native_state(scheduled: Any) -> None:
        assert scheduled.finished_req_ids == {binding.native_request_id}
        entered.set()
        assert resume.wait(10), "test did not resume native cleanup"
        if native_fails:
            raise RuntimeError("native terminal cleanup failed")

    owner.hooks = SimpleNamespace(consume_native_state=consume_native_state)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(owner.release_terminal_if_drained)
        try:
            assert entered.wait(10), "terminal consumer did not enter native cleanup"
            assert owner.closed and owner.onela is None
            assert context._gr_execution_owner is None
            assert workspace.execution_owner is None
            with pytest.raises(RuntimeError, match="terminal native cleanup"):
                close_v2_runtime(worker)
            graph.clear.assert_not_called()
            assert workspace.radix_graphs == {0: selection_graph}
            assert worker._gr_gpu_stage_runner is owner
        finally:
            resume.set()
        if native_fails:
            with pytest.raises(RuntimeError, match="native terminal cleanup failed"):
                result.result(timeout=10)
        else:
            assert result.result(timeout=10)

    if native_fails:
        with pytest.raises(RuntimeError, match="terminal native cleanup"):
            close_v2_runtime(worker)
        graph.clear.assert_not_called()
        assert workspace.radix_graphs == {0: selection_graph}
    else:
        close_v2_runtime(worker)
        graph.clear.assert_called_once_with()
        assert workspace.radix_graphs == {}


def test_onela_cache_reinitialization_rebinds_prompt_views_only_after_drain() -> None:
    from vllm_gr.models.beam_model_spec import BeamModelSpec, GDNLayerSpec
    from vllm_gr.v1.worker.cuda.onela_backend import OneLABatch, OneLAWorkspace
    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_patch import (
        make_patched_initialize_kv_cache_v2,
    )

    worker = _worker()
    spec = BeamModelSpec(
        "Qwen3_5ForCausalLM", "qwen3_5_text", False, (GDNLayerSpec(0, 1, 1, 8, 8, 4),)
    )
    storage = OneLAWorkspace(spec, 4, 3, torch.device("cpu"), batch_sizes=(1, 2))
    worker.model_config = SimpleNamespace(mrope_num_dims=3)
    worker._gr_onela_workspace = storage
    worker.kv_cache_config = SimpleNamespace(num_blocks=3)
    layer = SimpleNamespace(conv1d=SimpleNamespace(weight=torch.empty(24, 1, 4)))
    worker.compilation_config = SimpleNamespace(static_forward_context={"gdn": layer})
    request = SimpleNamespace(req_id="r", block_ids=([2], [1]), prompt_len=7, num_computed_tokens=0)
    other = SimpleNamespace(req_id="s", block_ids=([1], [2]), prompt_len=3, num_computed_tokens=0)
    output = SimpleNamespace(
        scheduled_new_reqs=[other, request], num_scheduled_tokens={"r": 7, "s": 3}
    )
    stage = SimpleNamespace(
        request_ids=("r", "s"),
        beam_params=SimpleNamespace(beam_width=4, max_tokens=3),
        user_kv_cached_tokens=None,
        prefix_cached_tokens=0,
    )

    def bind_cache(runner: Any) -> None:
        layer.kv_cache = (torch.empty(3, 3, 24, dtype=torch.bfloat16), torch.empty(3, 1, 8, 8))
        runner._gr_beam_kv_cache_mapping = SimpleNamespace(
            full_attention_group_id=0,
            full_attention_layer_names=(),
            groups=(SimpleNamespace(block_size=4), SimpleNamespace(block_size=4)),
            layers=(SimpleNamespace(layer_name="gdn", layer_idx=0, kv_cache_group_id=1),),
        )

    initialize = make_patched_initialize_kv_cache_v2(bind_cache)
    initialize(worker)
    owner = worker._gr_gpu_stage_runner
    owner.closed = False
    output.num_scheduled_tokens["r"] = 6
    with pytest.raises(ValueError, match="complete prompt"):
        OneLABatch.from_prefill(worker, output, stage)
    output.num_scheduled_tokens["r"] = 7
    request.block_ids = ([2], [0])
    with pytest.raises(ValueError, match="non-null"):
        OneLABatch.from_prefill(worker, output, stage)
    request.block_ids = ([2], [1])
    # A cached prompt keeps its final state in the last block and runs only the suffix.
    # A managed history always runs alone.
    batch = output.scheduled_new_reqs, stage.request_ids
    output.scheduled_new_reqs, stage.request_ids = [request], ("r",)
    request.block_ids, request.num_computed_tokens = ([2, 1], [0, 1]), 4
    output.num_scheduled_tokens["r"] = 3
    with pytest.raises(ValueError, match="complete prompt"):
        OneLABatch.from_prefill(worker, output, stage)
    stage.user_kv_cached_tokens = 4
    cached = OneLABatch.from_prefill(worker, output, stage).layers["gdn"]
    assert cached.prompt_slots.tolist() == [1]
    request.block_ids = ([2, 1], [0, 0, 1])
    with pytest.raises(ValueError, match="one final native slot"):
        OneLABatch.from_prefill(worker, output, stage)
    request.block_ids, request.num_computed_tokens = ([2], [1]), 0
    output.num_scheduled_tokens["r"] = 7
    stage.user_kv_cached_tokens = None
    output.scheduled_new_reqs, stage.request_ids = batch
    owner.onela = OneLABatch.from_prefill(worker, output, stage)
    context = SimpleNamespace(
        registry=SimpleNamespace(num_active_sessions=0), _beam_width_pools={2: [object()]}
    )
    worker._gr_hybrid_beam_context = context
    old = owner.onela.layers["gdn"]
    graph = worker._beam_decode_graph
    with pytest.raises(RuntimeError, match="drain"):
        initialize(worker)
    assert worker._beam_decode_graph is graph
    graph.clear.assert_not_called()
    assert old.prompt_slots.tolist() == [1, 2]
    assert old.state.data_ptr() == layer.kv_cache[1].data_ptr()
    owner.closed, owner.onela = True, None
    initialize(worker)
    graph.clear.assert_called_once_with()
    assert worker._beam_decode_graph is None
    assert not hasattr(worker, "_gr_gpu_stage_runner")
    assert worker._gr_hybrid_beam_context is context
    assert not context._beam_width_pools
    assert worker._gr_onela_workspace is storage
    request.block_ids = ([2], [2])
    current = OneLABatch(worker, 1, 4, 2, [request]).layers["gdn"]
    assert current.prompt_slots.data_ptr() == storage.prompt_slots.data_ptr()
    assert current.prompt_slots.tolist() == [2]
    assert current.state.data_ptr() == layer.kv_cache[1].data_ptr() != old.state.data_ptr()
    assert current.conv.data_ptr() == layer.kv_cache[0].data_ptr() != old.conv.data_ptr()
    assert current.records.raw.size(0) == storage.max_tokens - 2
    assert current.progress is storage.progress
    other.block_ids = ([1], [1])
    rebound = OneLABatch.from_prefill(worker, output, stage)
    assert rebound.step == 0
    assert rebound.layers["gdn"].pending is None
    assert rebound.layers["gdn"].records is old.records
    assert rebound.layers["gdn"].state is current.state
    assert rebound.layers["gdn"].prompt_slots.tolist() == [2, 1]
    close_v2_model_runtime(worker)
    assert not hasattr(worker, "_gr_onela_workspace")


def test_cleanup_releases_generation_and_receipt_without_releasing_model_resources() -> None:
    import weakref

    worker = _worker()
    owner = worker._gr_gpu_stage_runner
    runtime = worker._gr_v2_runtime
    owner_ref, runtime_ref = weakref.ref(owner), weakref.ref(runtime)
    output = object()
    worker._gr_retirement_output = SimpleNamespace(owner=owner, _output=output)
    worker._gr_gpu_stage_runner_cache = {1: owner}
    worker._gr_gpu_stage_runner_cache_key = object()
    slice_workspace = worker._gr_head_slice_workspace = Mock()
    head_cache = object()
    worker.model.lm_head = SimpleNamespace(_gr_unconstrained_head_layout=head_cache)
    context = object()
    worker._beam_context = context
    worker._beam_postprocess_workspaces = SimpleNamespace(keys=())
    pool = worker._beam_postprocess_workspaces
    graph = worker._beam_decode_graph
    del owner, runtime
    close_v2_runtime(worker)
    close_v2_runtime(worker)
    assert owner_ref() is None and runtime_ref() is None
    graph.uninstall.assert_called_once()
    graph.clear.assert_called_once()
    assert worker.model.lm_head._gr_unconstrained_head_layout is head_cache
    slice_workspace.release.assert_called_once()
    assert not hasattr(worker, "_gr_head_slice_workspace")
    assert worker._beam_context is context and worker._beam_postprocess_workspaces is pool
    assert not hasattr(worker, "_gr_retirement_output")
    replacement = get_v2_runtime(worker)
    assert replacement.startup_failures is None
    assert not replacement.runtime_failures and not replacement.capture_failed
    assert replacement.inputs is None and replacement.capture_error is None


@pytest.mark.parametrize("native_fails", [False, True])  # type: ignore[misc]
def test_shutdown_invalidates_before_native_call_even_on_failure(native_fails: bool) -> None:
    worker = _worker()
    graph = worker._beam_decode_graph

    def native(runner: Any) -> None:
        assert not hasattr(runner, "_gr_v2_runtime")
        assert runner._beam_decode_graph is None
        assert runner.constraint_backend is None
        if native_fails:
            raise RuntimeError("native shutdown failed")

    wrapped = make_shutdown_with_constraint_backend(native, close_runtime=close_v2_runtime)
    if native_fails:
        with pytest.raises(RuntimeError, match="native shutdown failed"):
            wrapped(worker)
    else:
        wrapped(worker)
    graph.clear.assert_called_once()


@pytest.mark.parametrize("replacement", ["generation", "inputs", "model", "onela"])  # type: ignore[misc]
def test_new_shape_capture_cannot_rebind_a_stale_generation(
    monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeGraph
    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
        V2BeamDecodeGraph,
        V2RuntimeState,
    )

    worker = SimpleNamespace(model=object())
    runtime = get_v2_runtime(worker)
    runtime.inputs = cast(Any, object())
    graph = object.__new__(V2BeamDecodeGraph)
    graph.worker = worker
    graph.runtime = runtime
    graph.input_buffers = runtime.inputs
    graph._onela_ref = None
    graph.original_model = worker.model
    graph.wrapper = SimpleNamespace(concrete_cudagraph_entries={})
    graph.descriptor = object()
    if replacement == "generation":
        worker._gr_v2_runtime = V2RuntimeState(inputs=runtime.inputs)
    elif replacement == "inputs":
        runtime.inputs = None
    elif replacement == "onela":
        worker._gr_onela_workspace = object()
    else:
        worker.model = object()
    native_capture = Mock()
    monkeypatch.setattr(BeamDecodeGraph, "capture", native_capture)
    with pytest.raises(RuntimeError, match="changed after capture"):
        graph.capture(Mock(), persistent_install=False)
    assert graph.runtime is runtime
    native_capture.assert_not_called()
