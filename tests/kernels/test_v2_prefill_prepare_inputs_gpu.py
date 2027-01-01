# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def,no-untyped-call,misc"
"""Differential and lifetime tests for the split-out V2 GR Prefill input path."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm_gr.v1.worker.cuda.v2.gr_prefill_inputs import GRPrefillInputBuffers

pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
]


@pytest.mark.l2
@pytest.mark.parametrize("batch_size", [1, 4, 8, 16])
@pytest.mark.parametrize("moe_skip_padding", [False, True])
@torch.inference_mode()
def test_v2_prefill_prepare_inputs_matches_upstream_differential(
    batch_size: int,
    moe_skip_padding: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Differential test vs upstream GPUModelRunner.prepare_inputs for padded batches,
    prefix-cache hits, last-sampled-token handoff, and consecutive batch reuse.
    """
    from vllm import envs
    from vllm.config import CUDAGraphMode
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import get_v2_runtime
    from vllm_gr.v1.worker.cuda.v2.model_runner import CudaGRModelRunnerV2

    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", moe_skip_padding)

    max_reqs = max(batch_size + 2, 16)
    max_tokens = max_reqs * 48
    device = torch.device("cuda", torch.accelerator.current_device_index())

    def make_runner() -> CudaGRModelRunnerV2:
        runner: Any = CudaGRModelRunnerV2.__new__(CudaGRModelRunnerV2)
        runner.device = device
        runner.max_num_reqs = max_reqs
        runner.use_dcp = False
        runner.use_pp = False
        runner.input_buffers = InputBuffers(max_reqs, max_tokens, device)
        runner.req_states = RequestState(max_reqs, 64, max_tokens, 0, 512, device)
        runner.adaptive_verification = None
        runner.fast_prefill = None
        runner.pcp_manager = None
        runner.decode_query_len = 1
        runner.model_config = SimpleNamespace(rswa_window=None)
        runner.model_state = SimpleNamespace(num_new_sampled_tokens_per_step=1)
        return runner

    ref_runner = make_runner()
    cand_runner = make_runner()
    get_v2_runtime(cand_runner).prefill_fast_path_active = True
    prev_indices: list[tuple[torch.Tensor, list[int]]] = []

    # 4 rounds cycle staging slots 0 -> 1 -> 0 -> 1 with varying padding & prefix hits.
    for round_idx in range(4):
        schedule = SchedulerOutput.make_empty()
        total = 0
        for i in range(batch_size):
            req_id = f"req-{round_idx}-{i}"
            prompt_len = 12 + ((i * 5 + round_idx * 3) % 19)
            if round_idx == 0:
                computed = 0
            elif round_idx == 1:
                computed = (i % 3) * 4
            elif round_idx == 2:
                # Exercise deeper prefix-cache hits leaving a short tail.
                computed = prompt_len - 1 - (i % 3)
            else:
                # Exercise exact-length / post-prefill boundary when i == 0.
                computed = prompt_len if i == 0 else (i % 4) * 2
            prompt = [100 * (round_idx + 1) + i * 31 + t for t in range(prompt_len)]
            for r in (ref_runner, cand_runner):
                if round_idx > 0:
                    r.req_states.remove_request(f"req-{round_idx - 1}-{i}")
                r.req_states.add_request(req_id, prompt_len, prompt, computed, max_tokens=3)
                if computed >= prompt_len:
                    req_idx = r.req_states.req_id_to_index[req_id]
                    r.req_states.last_sampled_tokens[req_idx] = 777 + i
            sched_len = 1 if computed >= prompt_len else prompt_len - computed
            schedule.num_scheduled_tokens[req_id] = sched_len
            total += sched_len
        schedule.total_num_scheduled_tokens = total
        for r in (ref_runner, cand_runner):
            r.req_states.apply_staged_writes()

        padded_tokens = total + (16 if round_idx % 2 == 0 else 0)
        padded_reqs = min(max_reqs, batch_size + (2 if round_idx % 2 == 0 else 0))
        desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, padded_tokens, padded_reqs)
        ref_state, _ = ref_runner.gather_batch_req_state(schedule, dummy_run=False)
        cand_state, _ = cand_runner.gather_batch_req_state(schedule, dummy_run=False)
        ref_batch = ref_runner.prepare_inputs(schedule, ref_state, desc, num_active_loras=0)
        cand_batch = cand_runner.prepare_inputs(schedule, cand_state, desc, num_active_loras=0)

        assert cand_batch.req_ids == ref_batch.req_ids
        assert cand_batch.num_reqs == ref_batch.num_reqs
        assert cand_batch.num_reqs_after_padding == ref_batch.num_reqs_after_padding
        assert cand_batch.num_tokens == ref_batch.num_tokens
        assert cand_batch.num_tokens_after_padding == ref_batch.num_tokens_after_padding
        assert torch.equal(cand_batch.idx_mapping, ref_batch.idx_mapping)
        assert cand_batch.idx_mapping_np.tolist() == ref_batch.idx_mapping_np.tolist()
        assert torch.equal(cand_batch.expanded_idx_mapping, ref_batch.expanded_idx_mapping)
        assert torch.equal(cand_batch.expanded_local_pos, ref_batch.expanded_local_pos)
        assert torch.equal(cand_batch.query_start_loc, ref_batch.query_start_loc)
        assert cand_batch.query_start_loc_np.tolist() == ref_batch.query_start_loc_np.tolist()
        assert torch.equal(cand_batch.seq_lens, ref_batch.seq_lens)
        assert torch.equal(
            cand_runner.input_buffers.query_start_loc, ref_runner.input_buffers.query_start_loc
        )
        assert torch.equal(cand_runner.input_buffers.seq_lens, ref_runner.input_buffers.seq_lens)
        assert torch.equal(cand_batch.input_ids[:total], ref_batch.input_ids[:total])
        assert torch.equal(cand_batch.positions[:total], ref_batch.positions[:total])
        if moe_skip_padding:
            assert torch.equal(cand_batch.is_padding, ref_batch.is_padding)
        assert torch.equal(cand_batch.logits_indices, ref_batch.logits_indices)
        assert torch.equal(cand_batch.cu_num_logits, ref_batch.cu_num_logits)
        assert cand_batch.cu_num_logits_np.tolist() == ref_batch.cu_num_logits_np.tolist()
        assert torch.equal(cand_batch.seq_lens_cpu_upper_bound, ref_batch.seq_lens_cpu_upper_bound)
        assert (
            cand_batch.num_computed_tokens_np.tolist() == ref_batch.num_computed_tokens_np.tolist()
        )
        for field in (
            "prefill_len_np",
            "num_computed_prefill_tokens_np",
            "is_prefilling_np",
            "prefill_runs_as_decode_np",
            "max_seq_len_np",
        ):
            cand_val = getattr(cand_batch, field)
            ref_val = getattr(ref_batch, field)
            if ref_val is None:
                assert cand_val is None, field
            else:
                assert cand_val is not None, field
                assert cand_val.tolist() == ref_val.tolist(), field
        assert cand_batch.has_prefill == ref_batch.has_prefill
        assert cand_batch.decode_graph_eligible == ref_batch.decode_graph_eligible
        assert torch.equal(
            cand_runner.req_states.next_prefill_tokens,
            ref_runner.req_states.next_prefill_tokens,
        )

        # Prove the fused GR Prefill fast path ran when has_prefill is True,
        # and cleanly fell back to upstream when has_prefill is False.
        prefill_bufs = get_v2_runtime(cand_runner).prefill_inputs
        assert prefill_bufs is not None
        if cand_state.has_prefill:
            assert cand_batch.cu_num_logits.data_ptr() == prefill_bufs.cu_num_logits.data_ptr()
            assert (
                cand_batch.expanded_local_pos.data_ptr()
                == prefill_bufs.expanded_local_pos.data_ptr()
            )
        else:
            assert cand_batch.cu_num_logits.data_ptr() != prefill_bufs.cu_num_logits.data_ptr()
        prev_indices.append((cand_batch.logits_indices, ref_batch.logits_indices.tolist()))

    # Verify logits_indices remained non-aliasing across all 4 rounds.
    for indices, expected in prev_indices:
        assert indices.tolist() == expected


@pytest.mark.l2
@torch.inference_mode()
def test_v2_prefill_prepare_inputs_lookahead_and_fallback_guards() -> None:
    """Verify next_prefill_tokens lookahead parity and clean fallback when guards trigger."""
    from vllm.config import CUDAGraphMode
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import get_v2_runtime
    from vllm_gr.v1.worker.cuda.v2.model_runner import CudaGRModelRunnerV2

    device = torch.device("cuda", torch.accelerator.current_device_index())
    max_reqs, max_tokens = 8, 256

    def make_runner(num_spec_tokens: int) -> CudaGRModelRunnerV2:
        runner: Any = CudaGRModelRunnerV2.__new__(CudaGRModelRunnerV2)
        runner.device = device
        runner.max_num_reqs = max_reqs
        runner.use_dcp = False
        runner.use_pp = False
        runner.input_buffers = InputBuffers(max_reqs, max_tokens, device)
        runner.req_states = RequestState(max_reqs, 64, max_tokens, num_spec_tokens, 512, device)
        runner.adaptive_verification = None
        runner.fast_prefill = None
        runner.pcp_manager = None
        runner.decode_query_len = 1
        runner.model_config = SimpleNamespace(rswa_window=None)
        runner.model_state = SimpleNamespace(num_new_sampled_tokens_per_step=1)
        return runner

    ref_runner = make_runner(num_spec_tokens=3)
    cand_runner = make_runner(num_spec_tokens=3)
    runtime = get_v2_runtime(cand_runner)
    runtime.prefill_fast_path_active = True

    schedule = SchedulerOutput.make_empty()
    for i, (prompt_len, computed, sched_len) in enumerate([(20, 0, 12), (18, 4, 14), (16, 2, 13)]):
        req_id = f"la-{i}"
        prompt = [500 + i * 50 + t for t in range(prompt_len)]
        for r in (ref_runner, cand_runner):
            r.req_states.add_request(req_id, prompt_len, prompt, computed, max_tokens=4)
        schedule.num_scheduled_tokens[req_id] = sched_len
    schedule.total_num_scheduled_tokens = 12 + 14 + 13
    for r in (ref_runner, cand_runner):
        r.req_states.apply_staged_writes()

    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 48, 4)
    ref_state, _ = ref_runner.gather_batch_req_state(schedule, dummy_run=False)
    cand_state, _ = cand_runner.gather_batch_req_state(schedule, dummy_run=False)
    ref_batch = ref_runner.prepare_inputs(schedule, ref_state, desc, num_active_loras=0)
    cand_batch = cand_runner.prepare_inputs(schedule, cand_state, desc, num_active_loras=0)

    assert runtime.prefill_inputs is not None
    assert cand_batch.cu_num_logits.data_ptr() == runtime.prefill_inputs.cu_num_logits.data_ptr()
    assert torch.equal(cand_batch.input_ids[:39], ref_batch.input_ids[:39])
    assert torch.equal(cand_batch.positions[:39], ref_batch.positions[:39])
    assert torch.equal(
        cand_runner.req_states.next_prefill_tokens,
        ref_runner.req_states.next_prefill_tokens,
    )

    # Guard 1: fast path disabled falls back to upstream.
    runtime.prefill_fast_path_active = False
    fb_disabled = cand_runner.prepare_inputs(schedule, cand_state, desc, num_active_loras=0)
    assert fb_disabled.cu_num_logits.data_ptr() != runtime.prefill_inputs.cu_num_logits.data_ptr()

    # Guard 2: rswa_window set falls back to upstream even when fast path is active.
    runtime.prefill_fast_path_active = True
    cand_runner.model_config.rswa_window = 128
    assert cand_runner._try_prepare_gr_prefill_inputs(schedule, cand_state, desc, 0) is None
    cand_runner.model_config.rswa_window = None

    # Guard 3: spec decode tokens present falls back to upstream.
    schedule.scheduled_spec_decode_tokens = {"la-0": [1]}
    assert cand_runner._try_prepare_gr_prefill_inputs(schedule, cand_state, desc, 0) is None


@pytest.mark.l2
def test_prefill_input_buffers_rejects_capture_without_mutating_slot_or_host() -> None:
    """Capture rejection must happen before advancing _next_slot or writing pinned host."""
    bufs = GRPrefillInputBuffers(max_num_reqs=4, device="cuda")
    idx0 = np.array([0], dtype=np.int64)
    tok0 = np.array([8], dtype=np.int32)
    bufs.stage_and_upload(idx0, tok0, num_tokens=8, num_reqs_padded=1)
    torch.accelerator.synchronize()

    slot_before = bufs._next_slot
    host_before = bufs.host.clone()

    probe_in = torch.ones(8, device="cuda", dtype=torch.float32)
    probe_out = torch.empty_like(probe_in)
    capture_stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    torch.accelerator.synchronize()
    with torch.cuda.graph(graph, stream=capture_stream):
        probe_out.copy_(probe_in + 1.0)
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            bufs.stage_and_upload(
                np.array([2], dtype=np.int64),
                np.array([12], dtype=np.int32),
                num_tokens=12,
                num_reqs_padded=1,
            )
        probe_out.add_(2.0)

    assert bufs._next_slot == slot_before
    assert torch.equal(bufs.host, host_before)

    probe_in.fill_(5.0)
    graph.replay()
    torch.accelerator.synchronize()
    assert probe_out.tolist() == [8.0] * 8


@pytest.mark.l2
def test_prefill_input_buffers_ordered_slot_reuse_preserves_consumer_view() -> None:
    """When callers drain/order slot reuse after the prior consumer (worker contract),
    delayed readers of slot 0 observe their own idx_mapping across 0 -> 1 -> 0 uploads.
    """
    bufs = GRPrefillInputBuffers(max_num_reqs=4, device="cuda")
    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()
    tok = np.array([16], dtype=np.int32)

    with torch.cuda.stream(stream_a):
        idx0, _, _, _, _ = bufs.stage_and_upload(
            np.array([0], dtype=np.int64), tok, num_tokens=16, num_reqs_padded=1
        )
        torch.cuda._sleep(25_000_000)
        snap0 = idx0.clone()
        done_a = torch.Event()
        done_a.record(stream_a)

    # Ordering stream_b after stream_a (the worker-boundary drain contract)
    # guarantees slot 0 reuse on upload 2 cannot clobber snap0.
    with torch.cuda.stream(stream_b):
        stream_b.wait_event(done_a)
        idx1, _, _, _, _ = bufs.stage_and_upload(
            np.array([1], dtype=np.int64), tok, num_tokens=16, num_reqs_padded=1
        )
        snap1 = idx1.clone()
        idx2, _, _, _, _ = bufs.stage_and_upload(
            np.array([2], dtype=np.int64), tok, num_tokens=16, num_reqs_padded=1
        )
        snap2 = idx2.clone()

    torch.accelerator.synchronize()
    assert snap0.tolist() == [0]
    assert snap1.tolist() == [1]
    assert snap2.tolist() == [2]


@pytest.mark.l2
def test_prefill_input_buffers_waits_for_pending_h2d_before_host_reuse() -> None:
    """Delaying stream A *before* upload 0 keeps slot 0's H2D copy pending while
    the host immediately stages uploads 0, 1, 2 without a host drain. The host
    fence on h2d_done[0] must prevent upload 2 from clobbering upload 0's pinned
    source before the DMA executes.
    """
    bufs = GRPrefillInputBuffers(max_num_reqs=4, device="cuda")
    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()
    tok = np.array([16], dtype=np.int32)

    # Warm up the streams so the sleep kernel executes immediately without JIT.
    torch.accelerator.synchronize()

    with torch.cuda.stream(stream_a):
        torch.cuda._sleep(80_000_000)
        idx0, _, _, _, _ = bufs.stage_and_upload(
            np.array([0], dtype=np.int64), tok, num_tokens=16, num_reqs_padded=1
        )
        snap0 = idx0.clone()
        done_a = torch.Event()
        done_a.record(stream_a)

    # GPU-only ordering on stream_b does not stall the host thread; without
    # _wait_host_slot(0), upload 2 immediately overwrites host[0] with [2]
    # while stream_a is still sleeping ahead of upload 0's H2D copy.
    with torch.cuda.stream(stream_b):
        stream_b.wait_event(done_a)
        idx1, _, _, _, _ = bufs.stage_and_upload(
            np.array([1], dtype=np.int64), tok, num_tokens=16, num_reqs_padded=1
        )
        snap1 = idx1.clone()
        idx2, _, _, _, _ = bufs.stage_and_upload(
            np.array([2], dtype=np.int64), tok, num_tokens=16, num_reqs_padded=1
        )
        snap2 = idx2.clone()

    torch.accelerator.synchronize()
    assert snap0.tolist() == [0]
    assert snap1.tolist() == [1]
    assert snap2.tolist() == [2]


@pytest.mark.l2
@pytest.mark.parametrize("max_num_reqs", [7, 128])
def test_prefill_input_buffers_aligns_views_to_16_bytes_across_slots(
    max_num_reqs: int,
) -> None:
    """Both idx_mapping and staging_qsl stay 16-byte aligned in slots 0 and 1."""
    bufs = GRPrefillInputBuffers(max_num_reqs=max_num_reqs, device="cuda")
    seen_idx_ptrs: list[int] = []
    seen_qsl_ptrs: list[int] = []
    for slot in (0, 1):
        num_tokens = 8 + slot
        idx = np.array([slot], dtype=np.int64)
        tok = np.array([num_tokens], dtype=np.int32)
        idx_view, qsl_view, qsl_np, _, _ = bufs.stage_and_upload(
            idx, tok, num_tokens=num_tokens, num_reqs_padded=1
        )
        assert idx_view.data_ptr() % 16 == 0
        assert qsl_view.data_ptr() % 16 == 0
        assert bufs._host_idx_np[slot].ctypes.data % 16 == 0
        assert bufs._host_qsl_np[slot].ctypes.data % 16 == 0
        torch.accelerator.synchronize()
        assert idx_view.tolist() == [slot]
        assert qsl_np.tolist() == [0, num_tokens]
        assert qsl_view[:2].tolist() == [0, num_tokens]
        assert qsl_view[2:].tolist() == [num_tokens] * (max_num_reqs - 1)
        seen_idx_ptrs.append(idx_view.data_ptr())
        seen_qsl_ptrs.append(qsl_view.data_ptr())
    assert seen_idx_ptrs[0] != seen_idx_ptrs[1]
    assert seen_qsl_ptrs[0] != seen_qsl_ptrs[1]


@pytest.mark.l2
@pytest.mark.parametrize("initial_active", [False, True])
@pytest.mark.parametrize("should_raise", [False, True])
@torch.inference_mode()
def test_prefill_logits_hook_scopes_fast_path_and_restores_flag(
    initial_active: bool,
    should_raise: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Entering through CudaStageHooksV2.prefill_logits() enables the fused fast
    path during native execution and restores prefill_fast_path_active on both
    normal return and exception.
    """
    from dataclasses import replace

    from vllm.config import CUDAGraphMode
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.states import RequestState

    from tests.kernels.v2_input_test_utils import make_prefill_metadata
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2
    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import get_v2_runtime
    from vllm_gr.v1.worker.cuda.v2.model_runner import CudaGRModelRunnerV2

    device = torch.device("cuda", torch.accelerator.current_device_index())
    max_reqs, max_tokens = 4, 64
    prompt = [11, 22, 33, 44, 55, 66, 77]
    req_id = "session-0"

    worker: Any = CudaGRModelRunnerV2.__new__(CudaGRModelRunnerV2)
    worker.device = device
    worker.max_num_reqs = max_reqs
    worker.use_dcp = False
    worker.use_pp = False
    worker.input_buffers = InputBuffers(max_reqs, max_tokens, device)
    worker.req_states = RequestState(max_reqs, 64, max_tokens, 0, 512, device)
    worker.req_states.add_request(req_id, len(prompt), prompt, 0, max_tokens=3)
    worker.req_states.apply_staged_writes()
    worker.adaptive_verification = None
    worker.fast_prefill = None
    worker.pcp_manager = None
    worker.decode_query_len = 1
    worker.model_config = SimpleNamespace(rswa_window=None)
    worker.model_state = SimpleNamespace(num_new_sampled_tokens_per_step=1)
    worker.model = SimpleNamespace(compute_logits=lambda hidden: hidden)

    schedule = SchedulerOutput.make_empty()
    schedule.num_scheduled_tokens[req_id] = len(prompt)
    schedule.total_num_scheduled_tokens = len(prompt)
    schedule.gr_stage_metadata = {
        req_id: replace(
            make_prefill_metadata(),
            num_prompt_tokens=len(prompt),
            num_prompt_tokens_by_request=(len(prompt),),
        )
    }
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 16, 1)

    native_calls: list[Any] = []
    real_native_prepare = GPUModelRunner.prepare_inputs

    def spy_native_prepare(self: Any, *args: Any, **kwargs: Any) -> Any:
        native_calls.append(args)
        return real_native_prepare(self, *args, **kwargs)

    monkeypatch.setattr(GPUModelRunner, "prepare_inputs", spy_native_prepare)

    runtime = get_v2_runtime(worker)
    runtime.prefill_fast_path_active = initial_active
    hooks = CudaStageHooksV2(worker)
    inside_flag: list[bool] = []
    hook_batches: list[Any] = []

    def run_prefill(runner: Any, scheduled: SchedulerOutput) -> None:
        assert get_v2_runtime(runner).prefill_fast_path_active is True
        inside_flag.append(get_v2_runtime(runner).prefill_fast_path_active)
        batch_req_state, _ = runner.gather_batch_req_state(scheduled, dummy_run=False)
        batch = runner.prepare_inputs(scheduled, batch_req_state, desc, num_active_loras=0)
        hook_batches.append(batch)
        if should_raise:
            raise RuntimeError("injected prefill failure")
        runner.execute_model_state = SimpleNamespace(
            input_batch=batch,
            hidden_states=batch.input_ids.float()[:, None],
        )

    if should_raise:
        with pytest.raises(RuntimeError, match="injected prefill failure"):
            hooks.prefill_logits(run_prefill, schedule)
    else:
        logits = hooks.prefill_logits(run_prefill, schedule)
        assert logits.flatten().tolist() == [float(prompt[-1])]
        assert worker.execute_model_state is None

    assert inside_flag == [True]
    # Inside the hook, prepare_inputs() took the fused fast path without calling
    # native GPUModelRunner.prepare_inputs().
    assert native_calls == []
    assert runtime.prefill_inputs is not None
    assert (
        hook_batches[0].cu_num_logits.data_ptr() == runtime.prefill_inputs.cu_num_logits.data_ptr()
    )
    assert runtime.prefill_fast_path_active is initial_active

    # After exiting the hook, an ordinary prepare_inputs() delegates to native
    # GPUModelRunner.prepare_inputs() when the flag was initially False (and
    # stays on the fast path when it was initially True).
    post_state, _ = worker.gather_batch_req_state(schedule, dummy_run=False)
    post_batch = worker.prepare_inputs(schedule, post_state, desc, num_active_loras=0)
    if not initial_active:
        assert len(native_calls) == 1
        assert (
            post_batch.cu_num_logits.data_ptr() != runtime.prefill_inputs.cu_num_logits.data_ptr()
        )
    else:
        assert native_calls == []
        assert (
            post_batch.cu_num_logits.data_ptr() == runtime.prefill_inputs.cu_num_logits.data_ptr()
        )
