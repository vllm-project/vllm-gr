# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""L1 CPU tests for V2 dynamic-beam shared storage reuse and graph pre-capture."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.gr_config import worker_config
from vllm_gr.config.models import (
    MAX_NPU_BEAM_GRAPH_WIDTHS,
    ConstraintConfig,
    ConstraintMode,
    DeploymentOptions,
    GRConfig,
)
from vllm_gr.v1.beam.batch_contracts import BeamBatchParams, BeamOutputOptions
from vllm_gr.v1.beam.dispatch import (
    GR_STAGE_OUTPUT_ATTR,
    GRDeviceStateRef,
    GRStageKind,
    GRStageMetadata,
)
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.worker.cuda.beam_decode_graph import (
    BeamDecodeCaptureUnsupported,
    BeamDecodeGraphSignature,
)
from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
    _active_decode_width,
    _prune_shared_stage_pools,
    cuda_graph_runtime_stats,
)
from vllm_gr.v1.worker.cuda.gpu_dynamic_beam import GPUDynamicBeam
from vllm_gr.v1.worker.cuda.gr_inputs import GRInputBuffers, PreparedGRInputs
from vllm_gr.v1.worker.cuda.v1.gpu_beam_stage_runner_v1 import CudaStageHooksV1
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import (
    CudaStageHooksV2,
    should_replay_decode_graph_v2,
)
from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
    V2InputBuffers,
    capture_multibatch_forward,
    get_v2_runtime,
)
from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class _WeakNamespace(SimpleNamespace):
    """Weak-referenceable SimpleNamespace for GPUDynamicBeam's weakref.proxy(owner)."""


def _decode_metadata(
    *,
    batch_size: int = 1,
    max_width: int = 8,
    dynamic_widths: tuple[int, ...] | None = None,
    stage_index: int = 1,
    decode_step: int | None = 0,
    max_tokens: int = 3,
    session_id: str = "session-0",
) -> GRStageMetadata:
    request_ids = (
        (session_id,)
        if batch_size == 1
        else tuple(f"{session_id}-{index}" for index in range(batch_size))
    )
    return GRStageMetadata(
        session_id=session_id,
        dispatch_id=stage_index,
        stage_index=stage_index,
        kind=GRStageKind.DECODE,
        decode_step=decode_step,
        is_last_stage=stage_index == max_tokens - 1,
        input_device_state=GRDeviceStateRef(session_id, stage_index - 1),
        output_device_state=GRDeviceStateRef(session_id, stage_index),
        beam_params=BeamBatchParams(
            beam_width=max_width,
            max_tokens=max_tokens,
            temperature=0.0,
            stop_token_ids=(),
            ignore_stop_tokens=True,
            dynamic_beam_widths=dynamic_widths,
        ),
        output_options=BeamOutputOptions(
            num_return_sequences=dynamic_widths[-1] if dynamic_widths else max_width,
            include_stop_token=True,
            include_cumulative_logprob=True,
            include_parent_beam_indices=True,
        ),
        num_prompt_tokens=7 * batch_size,
        request_ids=request_ids,
        num_prompt_tokens_by_request=(7,) * batch_size,
        kv_blocks=((1,),) * batch_size,
    )


def _cpu_input_buffers(width: int = 8, max_batch: int = 4) -> GRInputBuffers:
    """Construct GRInputBuffers on CPU without requiring CUDA pinned memory."""
    buffers = object.__new__(GRInputBuffers)
    buffers.width = width
    buffers.max_batch = max_batch
    buffers.max_model_len = 64
    buffers.block_size = 16
    buffers.max_blocks = 4
    rows = max_batch * width
    sizes = {
        "positions": rows,
        "query": max_batch + 1,
        "sequence": max_batch,
        "prefix_lengths": max_batch,
        "blocks": max_batch * buffers.max_blocks,
        "logits": rows,
        "suffix_query": rows + 1,
        "suffix_lengths": rows,
        "suffix_offsets": rows + 1,
    }
    buffers.host = torch.empty((2, sum(sizes.values())), dtype=torch.int32)
    buffers.device = torch.empty(sum(sizes.values()), dtype=torch.int32)
    buffers.slices = {}
    offset = 0
    for name, size in sizes.items():
        buffers.slices[name] = slice(offset, offset + size)
        offset += size
    buffers.h2d_done = [SimpleNamespace(query=lambda: True), SimpleNamespace(query=lambda: True)]
    buffers.uploaded = [False, False]
    buffers.identities = [None, None]
    return buffers


def test_gr_input_buffers_accepts_subwidth_and_preserves_fixed_slice_offsets() -> None:
    buffers = _cpu_input_buffers(width=8, max_batch=4)
    reference_starts = {name: span.start for name, span in buffers.slices.items()}

    for batch_size, widths in ((1, (4, 2, 1)), (2, (8, 4, 2)), (4, (2, 2, 1))):
        meta = _decode_metadata(
            batch_size=batch_size,
            max_width=8,
            dynamic_widths=widths,
            stage_index=1,
            decode_step=0,
        )
        bindings = tuple(
            SimpleNamespace(session_id=meta.session_id, native_request_id=req_id)
            for req_id in meta.request_ids
        )
        prepared = buffers.prepare_cpu_batch(
            meta,
            bindings,
            block_ids_by_request=tuple([[1]] for _ in range(batch_size)),
            slot=0,
        )
        assert prepared.batch_view is not None
        assert prepared.batch_view.input_width == widths[0]
        assert len(prepared.layout["positions"]) == batch_size * widths[0]
        assert len(prepared.layout["suffix_lengths"]) == batch_size * widths[0]
        assert len(prepared.layout["suffix_query"]) == batch_size * widths[0] + 1
        assert {name: span.start for name, span in buffers.slices.items()} == reference_starts

    too_wide_meta = _decode_metadata(batch_size=1, max_width=8, dynamic_widths=(8, 4, 2))
    small_buffers = _cpu_input_buffers(width=4, max_batch=2)
    binding = SimpleNamespace(session_id=too_wide_meta.session_id, native_request_id="session-0")
    with pytest.raises(ValueError, match="within input buffer width"):
        small_buffers.prepare_cpu_batch(
            too_wide_meta, (binding,), block_ids_by_request=([[1]],), slot=0
        )


def test_v2_dynamic_activation_shares_worker_inputs_and_preserves_pointers() -> None:
    assert CudaStageHooksV2.uses_shared_worker_inputs is True
    assert CudaStageHooksV1.uses_shared_worker_inputs is False

    # Build a CPU V2InputBuffers without CUDA pinned memory.
    shared = _cpu_input_buffers(width=8, max_batch=4)
    shared.__class__ = V2InputBuffers
    rows = 4 * 8
    shared.input_ids = torch.empty(rows, dtype=torch.int32)
    shared.positions = torch.empty(rows, dtype=torch.int64)
    shared.slots = torch.full((rows,), -1, dtype=torch.int64)
    shared.execution_mask = torch.empty(rows, dtype=torch.bool)

    worker = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16))]
        ),
    )
    runtime = get_v2_runtime(worker)
    runtime.inputs = shared
    hooks = CudaStageHooksV2(worker)

    prefix_storage = torch.empty((4, 8, 3), dtype=torch.int32)
    context = SimpleNamespace(
        max_batch=4,
        max_decode_steps=3,
        pools=[SimpleNamespace(unshared_key=torch.empty(1))],
    )
    owner = _WeakNamespace(
        worker=worker,
        hooks=hooks,
        bindings=(SimpleNamespace(), SimpleNamespace()),
        beam=SimpleNamespace(
            state=SimpleNamespace(beam_width=8, max_new_tokens=3, device=torch.device("cpu")),
            workspace=SimpleNamespace(max_batch=4, prefix_token_ids=prefix_storage),
            session=SimpleNamespace(context=context),
        ),
    )
    owner.dynamic = GPUDynamicBeam(owner)

    for width in (8, 4, 2, 1):
        owner.dynamic.activate(width)
        expected_rows = 2 * width
        assert owner.inputs is shared
        assert not owner.dynamic.buffers
        assert owner.input_ids.shape == (expected_rows,)
        assert owner.positions.shape == (expected_rows,)
        assert owner.slots.shape == (expected_rows,)
        assert owner.execution_mask.shape == (expected_rows,)
        assert owner.prefixes.shape == (expected_rows, 3)
        assert owner.prefixes.is_contiguous()
        assert owner.input_ids.data_ptr() == shared.input_ids.data_ptr()
        assert owner.positions.data_ptr() == shared.positions.data_ptr()
        assert owner.slots.data_ptr() == shared.slots.data_ptr()
        assert owner.execution_mask.data_ptr() == shared.execution_mask.data_ptr()
        assert owner.prefixes.data_ptr() == prefix_storage.data_ptr()

    for invalid_width in (0, 9):
        with pytest.raises(ValueError, match="exceeds V2 shared input buffer capacity"):
            owner.dynamic.activate(invalid_width)
        # Rejected width must not mutate previously bound owner slices.
        assert owner.input_ids.shape == (2,)
        assert owner.positions.shape == (2,)
        assert owner.slots.shape == (2,)
        assert owner.execution_mask.shape == (2,)
        assert owner.prefixes.shape == (2, 3)


def test_active_decode_width_prefers_prepared_batch_view() -> None:
    meta = _decode_metadata(batch_size=2, max_width=8, dynamic_widths=(4, 2, 1), stage_index=1)
    view = BeamBatchExecutionView.from_stage_metadata(meta)
    owner = SimpleNamespace(
        prepared=PreparedGRInputs(meta, (), 0, {}, batch_view=view),
        inputs=SimpleNamespace(width=8),
        beam=SimpleNamespace(state=SimpleNamespace(beam_width=8)),
    )
    assert _active_decode_width(owner) == 4
    owner.prepared = None
    assert _active_decode_width(owner) == 8
    owner.inputs = None
    assert _active_decode_width(owner) == 8


def test_prune_shared_stage_pools_retains_captured_configured_and_upcoming_widths() -> None:
    context = SimpleNamespace(
        max_beams=16,
        registry=SimpleNamespace(num_active_sessions=0),
        _npu_beam_width_pools={2: ["p2"], 3: ["p3"], 4: ["p4"], 6: ["p6"], 8: ["p8"]},
    )
    graph = SimpleNamespace(
        _bindings={
            BeamDecodeGraphSignature(1, 16, 16): (),
            BeamDecodeGraphSignature(1, 8, 8): (),
        }
    )
    worker = SimpleNamespace(_beam_decode_graph=graph)
    cfg = SimpleNamespace(beam_graph_widths=(4,))
    meta = _decode_metadata(batch_size=1, max_width=16, dynamic_widths=(6, 2, 1), stage_index=1)
    view = BeamBatchExecutionView.from_stage_metadata(meta)

    released = _prune_shared_stage_pools(worker, context, cfg, view)

    # Kept: 8 (captured), 4 (configured), 6 & 2 (upcoming decode inputs).
    # Pruned: 3 (stale ad-hoc width from an earlier uncaptured session).
    assert released == (3,)
    assert sorted(context._npu_beam_width_pools) == [2, 4, 6, 8]


def test_v2_decode_logits_enforces_width_cap_without_discarding_existing_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = GRConfig(
        beam_graph_enabled=True,
        beam_max_width=16,
        deployment=DeploymentOptions(beam_batch_sizes=(1, 2)),
    )
    worker = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        vllm_config=worker_config(cfg),
        device="cuda",
    )
    existing_bindings = {
        BeamDecodeGraphSignature(1, width, width): ()
        for width in range(16, 16 - MAX_NPU_BEAM_GRAPH_WIDTHS, -1)
    }
    graph = Mock(ready=False, _bindings=dict(existing_bindings))
    hooks = CudaStageHooksV2(worker)
    monkeypatch.setattr(hooks, "decode_graph", Mock(return_value=graph))

    # A 9th distinct width (W=2) runs eager without capturing or discarding.
    meta_cap = _decode_metadata(batch_size=1, max_width=16, dynamic_widths=(2, 2, 1), stage_index=1)
    owner = SimpleNamespace(
        bindings=(None,),
        inputs=SimpleNamespace(width=16),
        prepared=PreparedGRInputs(
            meta_cap, (), 0, {}, batch_view=BeamBatchExecutionView.from_stage_metadata(meta_cap)
        ),
        dynamic=object(),
        _forward=Mock(return_value="eager-cap"),
        _forward_hidden=Mock(),
    )
    assert hooks.decode_logits(owner) == "eager-cap"
    assert owner.graph is None
    graph.capture.assert_not_called()
    graph.clear.assert_not_called()
    assert set(graph._bindings) == set(existing_bindings)

    # An already-captured width (W=16) at a new batch size B=2 is STILL allowed to capture.
    meta_reuse = _decode_metadata(
        batch_size=2, max_width=16, dynamic_widths=(16, 8, 4), stage_index=1
    )
    owner_b2 = SimpleNamespace(
        bindings=(None, None),
        inputs=SimpleNamespace(width=16),
        prepared=PreparedGRInputs(
            meta_reuse,
            (),
            0,
            {},
            batch_view=BeamBatchExecutionView.from_stage_metadata(meta_reuse),
        ),
        dynamic=object(),
        _forward=Mock(return_value="eager"),
        _forward_hidden=Mock(),
    )

    def mark_ready(*args: object, **kwargs: object) -> None:
        graph.ready = True

    graph.capture.side_effect = mark_ready
    graph.replay.return_value = "hidden"
    monkeypatch.setattr(
        "vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2._hidden_logits",
        lambda _owner, hidden: f"logits:{hidden}",
    )
    assert hooks.decode_logits(owner_b2) == "logits:hidden"
    graph.capture.assert_called_once()


def test_v2_startup_precaptures_beam_graph_widths_matrix_and_tracks_shape_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = GRConfig(
        beam_graph_enabled=True,
        beam_worker_decision=True,
        beam_max_width=16,
        beam_max_decode_steps=3,
        beam_graph_widths=(4, 8),
        constraint=ConstraintConfig(mode=ConstraintMode.NONE),
        deployment=DeploymentOptions(beam_batch_sizes=(1, 2)),
    )
    worker = SimpleNamespace(
        device="cuda:0",
        model_config=SimpleNamespace(enforce_eager=False),
        vllm_config=worker_config(
            cfg, SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4))
        ),
    )
    monkeypatch.setattr(
        "vllm_gr.v1.attention.backends.beam_prefix_calibrate.ensure_prefix_calibration",
        lambda _worker: None,
    )
    monkeypatch.setattr("vllm_gr.v1.worker.gr_startup._capture_enabled", lambda _worker: True)

    captured_calls: list[tuple[int, int | None]] = []
    ready_shapes: set[tuple[int, int]] = set()

    def fake_capture_batch(
        _worker: object,
        batch_size: int,
        *,
        hooks_type: object,
        allow_eager_fallback: bool,
        width: int | None = None,
        radix_capture_rows: dict[tuple[int, int], bool] | None = None,
    ) -> str | None:
        assert hooks_type is CudaStageHooksV2
        captured_calls.append((batch_size, width))
        effective_width = 16 if width is None else width
        if (batch_size, effective_width) == (2, 8):
            return "shape (2, 8) unsupported"
        ready_shapes.add((batch_size, effective_width))
        return None

    monkeypatch.setattr("vllm_gr.v1.worker.cuda.stage_capture._capture_batch", fake_capture_batch)

    assert capture_multibatch_forward(worker) is True
    # Peak width (16) omits `width` kwarg; extra widths run descending (8 then 4).
    assert captured_calls == [
        (1, None),
        (2, None),
        (1, 8),
        (2, 8),
        (1, 4),
        (2, 4),
    ]
    runtime = get_v2_runtime(worker)
    assert runtime.startup_failures == {}
    assert runtime.startup_shape_failures == {(2, 8): "shape (2, 8) unsupported"}
    assert runtime.capture_failed is False

    # (2, 8) is refused locally without poisoning fixed-width (2, 16) or (2, 4).
    assert should_replay_decode_graph_v2(worker, None, batch_size=2, beam_width=8) is False
    with pytest.raises(RuntimeError, match="graph is still published"):
        should_replay_decode_graph_v2(worker, object(), batch_size=2, beam_width=8)
    with pytest.raises(RuntimeError, match="requires successful startup capture"):
        should_replay_decode_graph_v2(worker, None, batch_size=2, beam_width=16)

    # Repeated startup verifies every non-failed (batch, width) shape.
    worker._gr_gpu_stage_runner = SimpleNamespace(closed=True, hooks=CudaStageHooksV2(worker))
    worker._beam_decode_graph = SimpleNamespace(
        select=lambda batch, width: SimpleNamespace(ready=(batch, width) in ready_shapes)
    )
    assert capture_multibatch_forward(worker) is True
    ready_shapes.remove((1, 4))
    with pytest.raises(RuntimeError, match="Published Decode graph is not ready"):
        capture_multibatch_forward(worker)


def test_get_beam_graph_runtime_stats_exposes_cuda_captured_shapes() -> None:
    cfg = GRConfig(beam_graph_enabled=True, beam_max_width=16)
    graph = SimpleNamespace(
        _bindings={
            BeamDecodeGraphSignature(2, 8, 16): (),
            BeamDecodeGraphSignature(1, 16, 16): (),
            BeamDecodeGraphSignature(1, 8, 8): (),
            BeamDecodeGraphSignature(1, 8, 8, prefix_bucket=512): (),
        }
    )
    runner = SimpleNamespace(
        device="cuda:0",
        vllm_config=worker_config(cfg),
        _beam_graph_keys={8, 16},
        _beam_decode_graph=graph,
        _beam_graph_full_dispatch_count=3,
    )
    runner.gr_graph_runtime_stats = lambda: cuda_graph_runtime_stats(runner)
    stats = get_beam_graph_runtime_stats(SimpleNamespace(model_runner=runner))
    assert stats["captured_shapes"] == [(1, 8), (1, 16), (2, 8)]


def test_v2_runtime_capture_refusal_uses_active_decode_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = GRConfig(
        beam_graph_enabled=True,
        beam_max_width=8,
        deployment=DeploymentOptions(beam_batch_sizes=(1,)),
    )
    worker = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        vllm_config=worker_config(cfg),
        device="cuda",
    )
    graph = Mock(ready=False, _bindings={})
    graph.capture.side_effect = BeamDecodeCaptureUnsupported("refused")
    hooks = CudaStageHooksV2(worker)
    monkeypatch.setattr(hooks, "decode_graph", Mock(return_value=graph))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())

    meta = _decode_metadata(batch_size=1, max_width=8, dynamic_widths=(4, 2, 1), stage_index=1)
    owner = SimpleNamespace(
        bindings=(None,),
        inputs=SimpleNamespace(width=8),
        prepared=PreparedGRInputs(
            meta, (), 0, {}, batch_view=BeamBatchExecutionView.from_stage_metadata(meta)
        ),
        dynamic=object(),
        _forward=Mock(return_value="eager"),
        _forward_hidden=Mock(),
    )
    assert hooks.decode_logits(owner) == "eager"
    hooks.decode_graph.assert_called_once_with(1, 4)
    assert list(get_v2_runtime(worker).runtime_failures) == [(1, 4)]


def test_get_stage_runner_v2_never_discards_graphs_on_dynamic_or_batch_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard the exact branch in get_stage_runner that previously discarded V2 graphs."""
    import vllm_gr.v1.worker.cuda.gpu_beam_stage_runner as runner_mod
    import vllm_gr.v1.worker.cuda.gpu_dynamic_beam as dyn_mod
    from vllm_gr.v1.attention.backends.beam_attn import BeamAttentionImpl

    discard_calls: list[tuple[object, object]] = []
    prune_calls: list[tuple[object, object]] = []
    monkeypatch.setattr(
        dyn_mod,
        "discard_dynamic_graphs",
        lambda worker, context: discard_calls.append((worker, context)),
    )

    def record_prune(worker: Any, context: Any, cfg: Any, view: Any) -> tuple[int, ...]:
        prune_calls.append((context, view.dynamic_beam_widths))
        return ()

    monkeypatch.setattr(runner_mod, "_prune_shared_stage_pools", record_prune)

    cfg = GRConfig(
        beam_graph_enabled=True,
        beam_worker_decision=True,
        beam_max_width=4,
        beam_max_decode_steps=3,
        beam_adapter_cache_enabled=True,
        constraint=ConstraintConfig(mode=ConstraintMode.NONE),
        deployment=DeploymentOptions(beam_batch_sizes=(1, 2)),
    )
    layer_impl = object.__new__(BeamAttentionImpl)
    layer_impl.sliding_window = (-1, -1)
    layers = {"layer.0": SimpleNamespace(impl=layer_impl)}

    class FakeRegistry:
        num_active_sessions = 0

        def allocate(self, request_id: str, width: int, prompt_tokens: int) -> int:
            idx = self.num_active_sessions
            self.num_active_sessions += 1
            return idx

    context = SimpleNamespace(
        max_batch=8,
        max_beams=4,
        max_decode_steps=3,
        registry=FakeRegistry(),
        decision=SimpleNamespace(
            sequence=torch.empty((8, 4, 3), dtype=torch.int32),
            active_mask=torch.empty((8, 4), dtype=torch.bool),
            input_ids=torch.empty((8, 4), dtype=torch.int32),
            beam_scores=torch.empty((8, 4), dtype=torch.float32),
            num_active_beams=torch.empty(8, dtype=torch.int32),
            is_initialized=torch.empty(8, dtype=torch.bool),
            num_generated_tokens=torch.empty(8, dtype=torch.int32),
            num_decode_steps=torch.empty(8, dtype=torch.int32),
            is_finished=torch.empty(8, dtype=torch.bool),
            error_code=torch.empty(8, dtype=torch.int32),
        ),
        pools=[SimpleNamespace(unshared_key=torch.empty(1))],
        _gr_execution_owner=None,
    )
    workspace = SimpleNamespace(
        max_batch=8,
        execution_owner=None,
        state_scratch=object(),
        prefix_token_ids=torch.empty((8, 4, 3), dtype=torch.int32),
    )

    worker = SimpleNamespace(
        device=torch.device("cuda"),
        speculative_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
        ),
        model_config=SimpleNamespace(
            dtype=torch.float16,
            max_model_len=64,
            enforce_eager=False,
            is_encoder_decoder=False,
            is_hybrid=False,
            get_head_size=lambda: 32,
        ),
        supports_mm_inputs=False,
        cache_config=SimpleNamespace(cache_dtype="auto"),
        vllm_config=worker_config(
            cfg, SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=True))
        ),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=["layer.0"], kv_cache_spec=SimpleNamespace(block_size=16)
                )
            ]
        ),
        compilation_config=SimpleNamespace(static_forward_context=layers),
        _beam_context=context,
        _beam_postprocess_workspaces=SimpleNamespace(require=lambda _key: workspace),
        _beam_sessions={},
    )

    monkeypatch.setattr(
        runner_mod,
        "BeamSearchSession",
        lambda req_id, slot, ctx: SimpleNamespace(
            request_id=req_id, slot=slot, context=ctx, begin_session=lambda *a, **k: None
        ),
    )

    def fake_beam_runner(session: Any, state: Any, ws: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(
            session=session,
            state=state,
            workspace=ws,
            _resource_key=("rk",),
            _scratch_owner=ws.state_scratch,
            rebind_session=lambda _s: None,
        )

    class FakeBeamSearchRunner:
        validate_resources = staticmethod(lambda *a, **k: ("rk",))

        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            return fake_beam_runner(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "BeamSearchRunner", FakeBeamSearchRunner)
    monkeypatch.setattr(
        runner_mod,
        "BeamBatchSearchRunner",
        lambda runners, view: SimpleNamespace(
            runners=runners,
            layout=view,
            state=runners[0].state,
            session=runners[0].session,
            workspace=runners[0].workspace,
            reset_for_session=lambda: None,
        ),
    )
    monkeypatch.setattr(
        runner_mod,
        "BeamSearchState",
        lambda decision, **kw: SimpleNamespace(
            decision=decision,
            beam_width=kw["beam_width"],
            max_new_tokens=kw["max_new_tokens"],
            stop_token_ids_config=kw["stop_token_ids"],
            ignore_stop_tokens_config=kw["ignore_stop_tokens"],
            candidate_width=kw["candidate_width"],
            device=torch.device("cpu"),
        ),
    )

    def fake_stage_runner(
        w: Any,
        beam: Any,
        bindings: Any,
        backend: Any,
        *,
        hooks: Any,
        trie_ids: Any = None,
    ) -> SimpleNamespace:
        adapter = _WeakNamespace(
            worker=w,
            beam=beam,
            bindings=bindings,
            binding=bindings[0],
            backend=backend,
            hooks=hooks,
            closed=False,
            graph=None,
            dynamic=None,
            prefixes=None,
            configure_trie_ids=lambda _t: None,
        )
        context._gr_execution_owner = adapter
        workspace.execution_owner = adapter
        return adapter

    monkeypatch.setattr(runner_mod, "GPUBeamStageRunner", fake_stage_runner)

    def run_session(hooks_type: type, batch_size: int, widths: tuple[int, ...] | None) -> None:
        m = replace(
            _decode_metadata(
                batch_size=batch_size,
                max_width=4,
                dynamic_widths=widths,
                stage_index=0,
                decode_step=None,
            ),
            kind=GRStageKind.PREFILL,
            input_device_state=None,
            kv_blocks=None,
        )
        scheduled = SimpleNamespace(num_scheduled_tokens=dict.fromkeys(m.request_ids, 7))
        setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {m.session_id: m})
        adapter = runner_mod.get_stage_runner(worker, scheduled, hooks_type=hooks_type)
        # Drain the fake session cleanly before the next one.
        adapter.closed = True
        context._gr_execution_owner = None
        workspace.execution_owner = None
        context.registry.num_active_sessions = 0
        worker._beam_sessions.clear()

    # V2: switch across B=1 dynamic -> B=2 dynamic -> B=1 different schedule -> B=1 fixed.
    for batch_size, widths in (
        (1, (4, 2, 1)),
        (2, (4, 2, 1)),
        (1, (2, 2, 1)),
        (1, None),
        (2, (2, 1, 1)),
    ):
        run_session(CudaStageHooksV2, batch_size, widths)

    assert discard_calls == []
    assert [w for _, w in prune_calls] == [(4, 2, 1), (4, 2, 1), (2, 2, 1), None, (2, 1, 1)]

    # V1 preserves its existing discard_dynamic_graphs contract on dynamic switches.
    del worker._gr_gpu_stage_runner
    worker._gr_gpu_stage_runner_cache = {}
    if hasattr(worker, "_gr_gpu_stage_runner_cache_key"):
        del worker._gr_gpu_stage_runner_cache_key
    run_session(CudaStageHooksV1, 1, (4, 2, 1))
    run_session(CudaStageHooksV1, 2, (2, 2, 1))
    assert len(discard_calls) >= 1
