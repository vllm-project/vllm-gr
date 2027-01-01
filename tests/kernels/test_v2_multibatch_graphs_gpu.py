# mypy: disable-error-code="no-untyped-def,no-untyped-call"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Actual CUDA replay survives B switches and a shape-local capture refusal."""

import gc
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.worker.workspace import WorkspaceManager

from tests.constraints.test_table import make_table
from tests.helpers.gr_config import update_worker_config
from tests.kernels.beam_stage_test_utils import (
    admission_worker,
    dispatch,
    install_decode_model,
    metadata,
)
from vllm_gr.config.models import DeploymentOptions
from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
from vllm_gr.constraints.loader import _upload_cuda_backend
from vllm_gr.v1.beam.dispatch import GRStageKind
from vllm_gr.v1.worker.cuda import gr_inputs
from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
    get_stage_runner,
)
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import (
    CudaStageHooksV2,
)
from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
    capture_multibatch_forward,
    close_v2_runtime,
    get_v2_runtime,
)
from vllm_gr.v1.worker.model_runner_patch import make_load_model_with_constraint_backend

pytestmark = [
    pytest.mark.cuda_merge,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


def _single_request_worker():
    gc.collect()
    worker = admission_worker(max_rows=32)
    worker.model_config.enforce_eager = False
    update_worker_config(worker, beam_graph_enabled=True)
    update_worker_config(worker, beam_worker_decision=True)
    update_worker_config(worker, deployment=DeploymentOptions(beam_batch_sizes=(1,)))

    worker.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=True, max_num_seqs=8)
    install_decode_model(worker, lambda ids, pos: (ids + pos)[:, None].to(torch.float16))
    return worker


@pytest.mark.l2
@pytest.mark.gpu_test
@torch.inference_mode()
def test_single_decode_reuses_startup_specialization(monkeypatch):
    worker = _single_request_worker()
    kernel = gr_inputs.bind_single_decode
    run = kernel.run
    calls = []

    def observe(*args, **kwargs):
        compiled = run(*args, **kwargs)
        calls.append((kwargs["warmup"], compiled))
        return compiled

    monkeypatch.setattr(kernel, "run", observe)
    assert capture_multibatch_forward(worker)
    assert len(calls) == 1
    warmup, specialization = calls[0]
    assert warmup and specialization is not None

    owner = get_stage_runner(worker, dispatch(metadata()), hooks_type=CudaStageHooksV2)
    try:
        state = owner.beam.state
        state.is_initialized[0] = True
        state.active_mask[0].fill_(True)
        state.input_ids[0].fill_(7)
        for step in (0, 1):
            state.num_generated_tokens[0] = step + 1
            state.num_decode_steps[0] = step
            decode = replace(metadata(step + 1), kv_blocks=((1,),))
            owner.prepared = owner.prepare_cpu(decode, step)
            owner._bind_attention(decode)
            gr_inputs.bind_device_inputs(owner.prepared, owner)
            assert len(calls) == step + 2
            warmup, launched = calls[-1]
            assert not warmup and launched is specialization
            assert owner.input_ids.tolist() == [7] * 4
    finally:
        done = torch.Event()
        done.record()
        owner.release(owner.binding, consumer_done=done)


@torch.inference_mode()
def test_runtime_recapture_refusal_preserves_live_request(monkeypatch):
    worker = _single_request_worker()
    assert capture_multibatch_forward(worker)
    graph = worker._beam_decode_graph
    assert graph.ready
    graph.clear()
    get_v2_runtime(worker).graphs_discarded = True
    m = metadata()
    scheduled = dispatch(m)
    owner = get_stage_runner(worker, scheduled, hooks_type=CudaStageHooksV2)
    decode = replace(m, kind=GRStageKind.DECODE, stage_index=1, decode_step=0, kv_blocks=((1,),))
    owner.prepared = owner.prepare_cpu(decode, 0)
    owner._bind_attention(decode)
    owner.input_ids.fill_(3)
    owner.positions.fill_(10)
    original = owner._forward_hidden
    attempts = []

    def refuse(capture):
        if capture:
            attempts.append(True)
            raise RuntimeError("operation not supported when stream is capturing")
        return original(capture)

    monkeypatch.setattr(owner, "_forward_hidden", refuse)
    for _ in range(2):
        result = owner.hooks.decode_logits(owner)
        torch.testing.assert_close(result[:, 0], torch.full_like(result[:, 0], 13))
    assert len(attempts) == 1
    assert owner.graph is None
    assert not torch.cuda.is_current_stream_capturing()
    done = torch.Event()
    done.record()
    owner.release(owner.binding, consumer_done=done)
    assert owner.closed and not worker._beam_sessions


@torch.inference_mode()  # type: ignore[misc]
def test_model_reload_retries_a_refused_decode_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """A replacement runtime must not inherit the previous one's refusals."""
    worker = _single_request_worker()
    assert capture_multibatch_forward(worker)
    # Refuse every capture attempt the way an unsupported op does. Only the
    # capture call is refused, so the shape stays servable through eager.
    refuse = [True]
    original = CudaStageHooksV2.forward_hidden

    def forward(
        self: Any,
        ids: torch.Tensor,
        positions: torch.Tensor,
        attention: Any,
        slots: Any,
        capture: bool,
        **kwargs: Any,
    ) -> Any:
        if capture and refuse[0]:
            raise RuntimeError("operation not supported when stream is capturing")
        return original(self, ids, positions, attention, slots, capture, **kwargs)

    monkeypatch.setattr(CudaStageHooksV2, "forward_hidden", forward)
    slots = iter((0, 1))

    def serve_decode() -> Any:
        m = metadata()
        scheduled = dispatch(m)
        owner = get_stage_runner(worker, scheduled, hooks_type=CudaStageHooksV2)
        decode = replace(
            m, kind=GRStageKind.DECODE, stage_index=1, decode_step=0, kv_blocks=((1,),)
        )
        owner.prepared = owner.prepare_cpu(decode, next(slots))
        owner._bind_attention(decode)
        owner.input_ids.fill_(3)
        owner.positions.fill_(10)
        result = owner.hooks.decode_logits(owner)
        torch.testing.assert_close(result[:, 0], torch.full_like(result[:, 0], 13))
        done = torch.Event()
        done.record()
        owner.release(owner.binding, consumer_done=done)
        assert owner.closed and not worker._beam_sessions
        return owner

    # The runtime capture is refused: eager serves the shape and records the one
    # geometry whose graph could not be built.
    worker._beam_decode_graph.clear()
    get_v2_runtime(worker).graphs_discarded = True
    assert serve_decode().graph is None
    assert list(get_v2_runtime(worker).runtime_failures) == [(1, 4)]

    # A complete load replaces this runtime; the record describes graphs that
    # only the retired runtime owned and must not outlive it.  Drive the real
    # entry point: it closes the previous runtime, then loads weights and
    # republishes a constraint table, which is what a model reload does.
    loaded: list[Any] = []

    def native_load(runner: Any) -> None:
        loaded.append(runner)

    def load_table(**kwargs: Any) -> Any:
        fresh, _ = _upload_cuda_backend(
            make_table(), device=kwargs["device"], max_top_k=4, max_rows=32
        )
        fresh.mark_ready()
        return fresh

    monkeypatch.setattr("vllm_gr.constraints.loader.load_constraint_backend", load_table)
    make_load_model_with_constraint_backend(native_load, close_runtime=close_v2_runtime)(worker)
    assert loaded == [worker]
    assert isinstance(worker.constraint_backend.get(), CUDAConstraintBackend)
    assert getattr(worker, "_gr_v2_runtime", None) is None

    # The replacement recaptures the same geometry and really replays it.
    refuse[0] = False
    assert capture_multibatch_forward(worker)
    replay = Mock(wraps=worker._beam_decode_graph.replay)
    monkeypatch.setattr(worker._beam_decode_graph, "replay", replay)
    forced = serve_decode()
    assert forced.graph is not None
    assert replay.call_count == 1


@pytest.mark.parametrize("refused_index", [None, 0, 1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("sizes", [(1, 2, 4), (1, 3, 7), (1, 6, 8)])  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_all_batches_capture_at_startup_and_reuse_storage(
    monkeypatch: pytest.MonkeyPatch, refused_index: int | None, sizes: tuple[int, ...]
) -> None:
    # Reclaim cycles from the previous parametrized worker before capture.
    # CUDAGraph destruction during another graph's capture invalidates CUDA.
    gc.collect()
    worker = admission_worker(max_rows=32)
    update_worker_config(worker, deployment=DeploymentOptions(beam_batch_sizes=sizes))
    del worker.use_async_scheduling  # V2 reads the resolved scheduler config.
    worker.model_config.enforce_eager = False
    update_worker_config(worker, beam_graph_enabled=True)
    update_worker_config(worker, beam_worker_decision=True)

    worker.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=True, max_num_seqs=8)

    # Like a Triton MoE layer, request native scratch proportional to the
    # live row count. A later resize would invalidate earlier captures.
    workspace = WorkspaceManager(worker.device)
    # Retain the captured views until the check so the allocator cannot
    # recycle a freed address and hide a workspace replacement.
    captured_scratch: list[torch.Tensor] = []

    def model(ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        (scratch,) = workspace.get_simultaneous(((ids.numel(), 128), torch.float16))
        if torch.cuda.is_current_stream_capturing():
            captured_scratch.append(scratch)
        scratch[:, 0].copy_(ids + pos)
        return scratch[:, :1].clone()

    refused = sizes[refused_index] if refused_index is not None else None
    install_decode_model(worker, model)
    original = CudaStageHooksV2.forward_hidden

    def forward(
        self: Any,
        ids: torch.Tensor,
        positions: torch.Tensor,
        attention: Any,
        slots: Any,
        capture: bool,
        **kwargs: Any,
    ) -> Any:
        if capture and refused is not None and ids.numel() == refused * 4:
            raise RuntimeError("operation not supported when stream is capturing")
        return original(self, ids, positions, attention, slots, capture, **kwargs)

    monkeypatch.setattr(CudaStageHooksV2, "forward_hidden", forward)
    assert capture_multibatch_forward(worker)
    graph = worker._beam_decode_graph
    assert {s.batch_size for s in graph._bindings} == {b for b in sizes if b != refused}
    # Check the addresses before replaying any potentially stale graph.
    (live,) = workspace.get_simultaneous(((sizes[-1] * 4, 128), torch.float16))
    assert len(captured_scratch) == len(graph._bindings)
    assert {view.data_ptr() for view in captured_scratch} == {live.data_ptr()}
    captured_scratch.clear()
    del live
    buffers = get_v2_runtime(worker).inputs
    addresses = (
        buffers.device.data_ptr(),
        buffers.input_ids.data_ptr(),
        buffers.positions.data_ptr(),
    )

    def forbid_capture(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("serving must never capture")

    monkeypatch.setattr(graph, "capture", forbid_capture)
    replay = Mock(wraps=graph.replay)
    monkeypatch.setattr(graph, "replay", replay)
    unselected = next(b for b in range(1, 9) if b not in sizes)
    for iteration, b in enumerate((1, sizes[-1], sizes[1], unselected, sizes[-1], 1)):
        ids = ("session-0",) + tuple(f"member-{i}" for i in range(1, b))
        m = replace(
            metadata(),
            request_ids=ids,
            num_prompt_tokens=7 * b,
            num_prompt_tokens_by_request=(7,) * b,
        )
        scheduled = dispatch(m)
        scheduled.num_scheduled_tokens = dict.fromkeys(ids, 7)
        owner = get_stage_runner(worker, scheduled, hooks_type=CudaStageHooksV2)
        decode = replace(
            m, kind=GRStageKind.DECODE, stage_index=1, decode_step=0, kv_blocks=((1,),) * b
        )
        owner.prepared = owner.prepare_cpu(decode, iteration % 2)
        owner._bind_attention(decode)
        assert owner.inputs is buffers
        assert (
            buffers.device.data_ptr(),
            owner.input_ids.data_ptr(),
            owner.positions.data_ptr(),
        ) == addresses
        owner.input_ids.copy_(torch.arange(b * 4, device=worker.device) + iteration)
        owner.positions.fill_(iteration + 10)
        before = replay.call_count
        result = owner.hooks.decode_logits(owner)
        assert replay.call_count - before == int(b in sizes and b != refused)
        torch.testing.assert_close(
            result[:, 0], (owner.input_ids + owner.positions).to(torch.float16)
        )
        done = torch.Event()
        done.record()
        owner.release(owner.binding, consumer_done=done)
        assert owner.closed and not worker._beam_sessions
    assert capture_multibatch_forward(worker)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.gpu_test  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_v2_dynamic_batch_and_schedule_switch_zero_recapture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V2 pre-captures (B, W) matrix and replays across B/schedule/fixed switches with 0 recaptures."""
    import msgspec

    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        _stage_graph_status,
        cuda_graph_runtime_stats,
    )
    from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats

    gc.collect()
    worker = admission_worker(max_rows=32)
    worker.gr_graph_runtime_stats = lambda: cuda_graph_runtime_stats(worker)
    sizes = (1, 2, 4)
    update_worker_config(
        worker,
        beam_graph_enabled=True,
        beam_worker_decision=True,
        beam_graph_widths=(2, 1),
        deployment=DeploymentOptions(beam_batch_sizes=sizes),
    )
    del worker.use_async_scheduling
    worker.model_config.enforce_eager = False
    worker.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=True, max_num_seqs=8)
    workspace = WorkspaceManager(worker.device)
    captured_scratch: list[torch.Tensor] = []

    def model(ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        (scratch,) = workspace.get_simultaneous(((ids.numel(), 128), torch.float16))
        if torch.cuda.is_current_stream_capturing():
            captured_scratch.append(scratch)
        scratch[:, 0].copy_(ids + pos)
        return scratch[:, :1].clone()

    install_decode_model(worker, model)

    assert capture_multibatch_forward(worker)
    graph = worker._beam_decode_graph
    expected_shapes = [(b, w) for b in sizes for w in (1, 2, 4)]
    assert sorted((s.batch_size, s.beam_width) for s in graph._bindings) == expected_shapes
    # Verify every dynamic/fixed startup capture binds the live WorkspaceManager
    # address before replaying any graph.
    (live,) = workspace.get_simultaneous(((sizes[-1] * 4, 128), torch.float16))
    assert len(captured_scratch) == len(graph._bindings)
    assert {view.data_ptr() for view in captured_scratch} == {live.data_ptr()}
    captured_scratch.clear()
    del live
    stats = get_beam_graph_runtime_stats(SimpleNamespace(model_runner=worker))
    assert stats["captured_shapes"] == expected_shapes
    assert _stage_graph_status(worker)["fallback_shapes"] == {}

    buffers = get_v2_runtime(worker).inputs
    assert buffers is not None
    addresses = (
        buffers.device.data_ptr(),
        buffers.input_ids.data_ptr(),
        buffers.positions.data_ptr(),
    )

    def forbid_capture(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("pre-captured dynamic/fixed V2 shapes must never recapture")

    monkeypatch.setattr(graph, "capture", forbid_capture)
    replay = Mock(wraps=graph.replay)
    monkeypatch.setattr(graph, "replay", replay)

    sequence = (
        (1, (4, 2, 1)),
        (2, (4, 2, 1)),
        (4, (2, 1, 1)),
        (1, None),
        (2, (2, 1, 1)),
        (1, (4, 2, 1)),
    )
    for session_idx, (batch_size, widths) in enumerate(sequence):
        ids = ("session-0",) + tuple(f"member-{i}" for i in range(1, batch_size))
        base = metadata()
        params = (
            base.beam_params
            if widths is None
            else msgspec.structs.replace(base.beam_params, dynamic_beam_widths=widths)
        )
        output_options = (
            base.output_options
            if widths is None
            else msgspec.structs.replace(base.output_options, num_return_sequences=widths[-1])
        )
        m = replace(
            base,
            beam_params=params,
            output_options=output_options,
            request_ids=ids,
            num_prompt_tokens=7 * batch_size,
            num_prompt_tokens_by_request=(7,) * batch_size,
        )
        scheduled = dispatch(m)
        scheduled.num_scheduled_tokens = dict.fromkeys(ids, 7)
        owner = get_stage_runner(worker, scheduled, hooks_type=CudaStageHooksV2)
        decode_widths = (4, 4) if widths is None else widths[:-1]
        for step, width in enumerate(decode_widths):
            decode = replace(
                m,
                kind=GRStageKind.DECODE,
                stage_index=step + 1,
                decode_step=step,
                is_last_stage=step == len(decode_widths) - 1,
                kv_blocks=((1,),) * batch_size,
            )
            owner.prepared = owner.prepare_cpu(decode, step % 2)
            owner._bind_attention(decode)
            assert owner.inputs is buffers
            assert (
                buffers.device.data_ptr(),
                owner.input_ids.data_ptr(),
                owner.positions.data_ptr(),
            ) == addresses
            rows = batch_size * width
            assert owner.input_ids.shape == (rows,)
            owner.input_ids.copy_(torch.arange(rows, device=worker.device) + session_idx + step)
            owner.positions.fill_(10 + session_idx + step)
            before = replay.call_count
            result = owner.hooks.decode_logits(owner)
            assert replay.call_count - before == 1
            torch.testing.assert_close(
                result[:, 0], (owner.input_ids + owner.positions).to(torch.float16)
            )
        done = torch.Event()
        done.record()
        owner.release(owner.binding, consumer_done=done)
        assert owner.closed and not worker._beam_sessions
    assert sorted((s.batch_size, s.beam_width) for s in graph._bindings) == expected_shapes

    # Dropping one batch must keep the width-2 binding for the others.
    # The last schedule (4, 2, 1) uses it only on the second Decode.
    graph.discard_geometry(4, 2)
    context = worker._beam_context
    pool = context._beam_width_pools[2][0]
    before = replay.call_count
    for target, name, replacement in (
        (pool, "unshared_key", pool.unshared_key.clone()),
        (pool, "unshared_value", pool.unshared_value.clone()),
        (pool, "unshared_value", pool.unshared_value.view(torch.int16)),
        (buffers, "input_ids", buffers.input_ids.clone()),
        (buffers, "input_ids", buffers.input_ids.view(torch.float32)),  # Same address, new dtype.
        (buffers, "positions", buffers.positions.clone()),
        (buffers, "positions", buffers.positions.view(-1, 4)),
        (buffers, "slots", buffers.slots.clone()),
        (buffers, "execution_mask", buffers.execution_mask.clone()),
        (buffers, "device", buffers.device.clone()),
        (context, "decode_step_buf", context.decode_step_buf.clone()),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, replacement)
            # Fixed schedules share the inputs but do not use the width-2 pool.
            requests = (scheduled,) if target is pool else (scheduled, dispatch(metadata()))
            for request in requests:
                with pytest.raises(ValueError, match="resource addresses or layouts changed"):
                    get_stage_runner(worker, request, hooks_type=CudaStageHooksV2)
            assert replay.call_count == before
            assert context.registry.num_active_sessions == 0
            assert not worker._beam_sessions


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.gpu_test  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_v2_uncaptured_adhoc_width_bounded_and_preserves_startup_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 9th distinct ad-hoc width runs eager cleanly without evicting captured V2 graphs."""
    import msgspec

    from vllm_gr.config.models import ConstraintConfig, ConstraintMode
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    gc.collect()
    worker = admission_worker(max_rows=32)
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=8,
        beam_width=10,
        top_k=10,
        max_decode_steps=3,
        device=worker.device,
        logits_dtype=torch.float16,
    )
    worker.constraint_backend = None
    worker._beam_postprocess_workspaces = SimpleNamespace(
        keys=(workspace.key,), require=Mock(return_value=workspace)
    )
    extra_widths = (9, 8, 7, 6, 5, 4, 3)
    update_worker_config(
        worker,
        beam_graph_enabled=True,
        beam_worker_decision=True,
        beam_max_width=10,
        beam_graph_widths=extra_widths,
        constraint=ConstraintConfig(mode=ConstraintMode.NONE),
        deployment=DeploymentOptions(beam_batch_sizes=(1,)),
    )
    del worker.use_async_scheduling
    worker.model_config.enforce_eager = False
    worker.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=True, max_num_seqs=8)
    install_decode_model(worker, lambda ids, pos: (ids + pos)[:, None].to(torch.float16))

    assert capture_multibatch_forward(worker)
    graph = worker._beam_decode_graph
    startup_shapes = [(1, w) for w in range(3, 11)]
    assert sorted((s.batch_size, s.beam_width) for s in graph._bindings) == startup_shapes
    startup_keys = set(graph._registries)

    def forbid_capture(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("width beyond 8-width cap must fall back to eager, not capture")

    monkeypatch.setattr(graph, "capture", forbid_capture)
    replay = Mock(wraps=graph.replay)
    monkeypatch.setattr(graph, "replay", replay)

    # Ad-hoc 9th distinct width W=2 runs eager cleanly and does not evict startup graphs.
    base = metadata()
    adhoc_params = msgspec.structs.replace(
        base.beam_params, beam_width=10, dynamic_beam_widths=(2, 2, 1)
    )
    adhoc_output = msgspec.structs.replace(base.output_options, num_return_sequences=1)
    m_adhoc = replace(base, beam_params=adhoc_params, output_options=adhoc_output)
    scheduled_adhoc = dispatch(m_adhoc)
    owner = get_stage_runner(worker, scheduled_adhoc, hooks_type=CudaStageHooksV2)
    decode_adhoc = replace(
        m_adhoc, kind=GRStageKind.DECODE, stage_index=1, decode_step=0, kv_blocks=((1,),)
    )
    owner.prepared = owner.prepare_cpu(decode_adhoc, 0)
    owner._bind_attention(decode_adhoc)
    owner.input_ids.copy_(torch.tensor([5, 6], dtype=torch.int32, device=worker.device))
    owner.positions.fill_(20)
    result = owner.hooks.decode_logits(owner)
    assert owner.graph is None
    assert replay.call_count == 0
    assert set(graph._registries) == startup_keys
    torch.testing.assert_close(
        result[:, 0], torch.tensor([25, 26], dtype=torch.float16, device=worker.device)
    )
    done = torch.Event()
    done.record()
    owner.release(owner.binding, consumer_done=done)
    assert 2 in getattr(worker._beam_context, "_beam_width_pools", {})

    # Next idle session prunes stale stage_pools[2] and replays startup graph (1, 10) with 0 recaptures.
    fixed_params = msgspec.structs.replace(base.beam_params, beam_width=10)
    fixed_output = msgspec.structs.replace(base.output_options, num_return_sequences=10)
    m_fixed = replace(base, beam_params=fixed_params, output_options=fixed_output)
    owner2 = get_stage_runner(worker, dispatch(m_fixed), hooks_type=CudaStageHooksV2)
    assert 2 not in getattr(worker._beam_context, "_beam_width_pools", {})
    decode_fixed = replace(
        m_fixed, kind=GRStageKind.DECODE, stage_index=1, decode_step=0, kv_blocks=((1,),)
    )
    owner2.prepared = owner2.prepare_cpu(decode_fixed, 1)
    owner2._bind_attention(decode_fixed)
    owner2.input_ids.copy_(torch.arange(10, dtype=torch.int32, device=worker.device))
    owner2.positions.fill_(30)
    result2 = owner2.hooks.decode_logits(owner2)
    assert replay.call_count == 1
    torch.testing.assert_close(
        result2[:, 0], (owner2.input_ids + owner2.positions).to(torch.float16)
    )
    done2 = torch.Event()
    done2.record()
    owner2.release(owner2.binding, consumer_done=done2)
    assert sorted((s.batch_size, s.beam_width) for s in graph._bindings) == startup_shapes

    # Replay width 10 then fall back to eager at 9th distinct width W=2, leaving
    # owner3.graph = None while the worker still owns live captured bindings.
    mixed_params = msgspec.structs.replace(
        base.beam_params, beam_width=10, dynamic_beam_widths=(10, 2, 1)
    )
    m_mixed = replace(base, beam_params=mixed_params, output_options=adhoc_output)
    owner3 = get_stage_runner(worker, dispatch(m_mixed), hooks_type=CudaStageHooksV2)
    decode_w10 = replace(
        m_mixed,
        kind=GRStageKind.DECODE,
        stage_index=1,
        decode_step=0,
        is_last_stage=False,
        kv_blocks=((1,),),
    )
    owner3.prepared = owner3.prepare_cpu(decode_w10, 0)
    owner3._bind_attention(decode_w10)
    owner3.input_ids.copy_(torch.arange(10, dtype=torch.int32, device=worker.device))
    owner3.positions.fill_(40)
    result_w10 = owner3.hooks.decode_logits(owner3)
    assert replay.call_count == 2
    torch.testing.assert_close(
        result_w10[:, 0], (owner3.input_ids + owner3.positions).to(torch.float16)
    )
    decode_w2 = replace(
        m_mixed,
        kind=GRStageKind.DECODE,
        stage_index=2,
        decode_step=1,
        is_last_stage=True,
        kv_blocks=((1,),),
    )
    owner3.prepared = owner3.prepare_cpu(decode_w2, 1)
    owner3._bind_attention(decode_w2)
    owner3.input_ids.copy_(torch.tensor([7, 8], dtype=torch.int32, device=worker.device))
    owner3.positions.fill_(50)
    result_w2 = owner3.hooks.decode_logits(owner3)
    assert owner3.graph is None
    assert replay.call_count == 2
    torch.testing.assert_close(
        result_w2[:, 0], torch.tensor([57, 58], dtype=torch.float16, device=worker.device)
    )
    done3 = torch.Event()
    done3.record()
    owner3.release(owner3.binding, consumer_done=done3)

    # Replacing capacity-width KV storage with a same-layout clone must fail
    # admission before replay even though owner3.graph was cleared by fallback.
    worker._beam_context.pools[0].unshared_key = worker._beam_context.pools[0].unshared_key.clone()
    with pytest.raises(ValueError, match="resource addresses or layouts changed"):
        get_stage_runner(worker, dispatch(m_fixed), hooks_type=CudaStageHooksV2)
    assert replay.call_count == 2
    assert worker._beam_context.registry.num_active_sessions == 0
    assert not worker._beam_sessions
