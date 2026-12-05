# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native input staging and cancellation across asynchronous Beam dispatches."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.kernels.beam_stage_test_utils import (
    dispatch,
    metadata,
    prepare_binding,
    runtime,
)
from tests.kernels.v2_input_test_utils import make_native_v2_worker
from vllm_gr.v1.beam.dispatch import GR_WORKER_RESULT_ATTR
from vllm_gr.v1.worker.cuda.v1.gpu_beam_stage_runner_v1 import CudaStageHooksV1
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2
from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import get_v2_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
# mypy: disable-error-code="no-untyped-def,no-untyped-call"


def release(owner):
    done = torch.Event()
    done.record()
    owner.release(owner.binding, consumer_done=done)


@pytest.mark.l2
@pytest.mark.parametrize("hooks_cls", [CudaStageHooksV1, CudaStageHooksV2])
@pytest.mark.parametrize("case", ["prefill", "decode", "terminal", "cancelled"])
@torch.inference_mode()
def test_native_output_completion_preserves_async_receipt(monkeypatch, hooks_cls, case):
    n = 1 if case == "terminal" else 3
    owner = runtime(n=n, hooks_cls=hooks_cls)
    if hooks_cls is CudaStageHooksV2:
        worker = make_native_v2_worker(list(range(7)))
        worker._beam_sessions = owner.worker._beam_sessions
        get_v2_runtime(worker).inputs = owner.inputs
        owner.worker = worker
        owner.hooks = CudaStageHooksV2(worker)
    owner.admit(dispatch(metadata(n=n)))
    owner.logits = torch.zeros((1, 6), device="cuda", dtype=torch.float16)
    if case in ("decode", "cancelled"):
        owner.sample().get_output()
        if case == "cancelled":
            owner.cancel(owner.binding)
        execution = owner.admit(dispatch(metadata(stage=1, n=n)))
        if case == "decode":
            prepare_binding(owner, execution.entries[0])
            owner.logits = torch.zeros((4, 6), device="cuda", dtype=torch.float16)
        else:
            owner.logits = None
    owner.worker.execute_model_state = object()
    connector = owner.worker.kv_connector_output = object()
    inputs = owner.inputs
    finish = Mock(wraps=owner.hooks.finish_native_output)
    monkeypatch.setattr(owner.hooks, "finish_native_output", finish)
    receipt = owner.sample()
    finish.assert_called_once_with()
    assert owner.pending is None
    assert owner.worker.execute_model_state is None
    assert owner.worker.kv_connector_output is (
        connector if hooks_cls is CudaStageHooksV2 else None
    )
    assert owner.inputs is inputs
    result = getattr(receipt.get_output(), GR_WORKER_RESULT_ATTR)["session-0"]
    assert result.produced_token_count == (0 if case == "cancelled" else 1)
    assert result.finished == (case in ("terminal", "cancelled"))
    if not owner.closed:
        release(owner)
    # Exercise the installed execute/sample wrappers after the GR receipt has
    # drained. Native work must consume its own fresh output, not old GR state.
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_gr.v1.worker.cuda.v1.gpu_model_runner_patch import (
        make_patched_sample_tokens_gpu,
    )
    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_patch import (
        make_patched_execute_model_v2,
        make_patched_sample_tokens_v2,
    )
    from vllm_gr.v1.worker.model_runner_common import (
        make_patched_execute_model,
    )

    worker = owner.worker
    worker._gr_gpu_stage_runner = owner
    state, output = object(), object()
    scheduled = SchedulerOutput.make_empty()

    def native_execute(runner, frame):
        assert runner is worker and frame is scheduled
        assert runner.execute_model_state is None
        runner.execute_model_state = state

    def native_sample(runner, grammar):
        assert runner is worker and grammar is None
        assert runner.execute_model_state is state
        runner.execute_model_state = None
        return output

    if hooks_cls is CudaStageHooksV2:
        execute = make_patched_execute_model_v2(native_execute)
        sample = make_patched_sample_tokens_v2(native_sample)
    else:
        execute = make_patched_execute_model(native_execute)
        sample = make_patched_sample_tokens_gpu(native_sample)
    assert execute(worker, scheduled) is None
    assert sample(worker, None) is output
    finish.assert_called_once_with()


@pytest.mark.l2
@pytest.mark.parametrize("hooks_cls", [CudaStageHooksV1, CudaStageHooksV2])
@pytest.mark.parametrize("fault", ["no_output", "partial_extent"])
def test_partial_gr_prefill_rejected_without_native_side_effects(monkeypatch, hooks_cls, fault):
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import execute_cuda_stage

    state, connector = object(), object()
    worker = SimpleNamespace(
        device="cuda", execute_model_state=state, kv_connector_output=connector
    )
    before = vars(worker).copy()
    scheduled = SchedulerOutput.make_empty()
    m = metadata(output=fault != "no_output")
    scheduled.gr_stage_metadata = {m.session_id: m}
    scheduled.num_scheduled_tokens = {m.session_id: 3}
    scheduled.total_num_scheduled_tokens = 3
    scheduled.scheduled_cached_reqs.req_ids = [m.session_id]
    scheduled.scheduled_cached_reqs.num_computed_tokens = [0]
    native = Mock(side_effect=AssertionError("partial GR Prefill executed"))
    finish = Mock(side_effect=AssertionError("partial GR Prefill cleaned native state"))
    monkeypatch.setattr(hooks_cls, "finish_native_output", finish)
    message = "complete, output-producing Prefill" if fault == "no_output" else "partial Prefill"
    with pytest.raises(ValueError, match=message):
        execute_cuda_stage(worker, scheduled, native, hooks_type=hooks_cls)
    native.assert_not_called()
    finish.assert_not_called()
    assert vars(worker) == before


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("consume_first", [False, True])
def test_running_cancel_drains_queued_stage_without_changing_beam_state(dtype, n, consume_first):
    owner = runtime(dtype, n)
    owner.admit(dispatch(metadata(n=n)))
    owner.logits = torch.zeros((1, 6), device="cuda", dtype=dtype)
    first = owner.sample()
    if consume_first:
        first.get_output()
    owner.cancel(owner.binding)
    state = owner.beam.state
    snapshot = {
        name: value.clone()
        for name, value in vars(state).items()
        if isinstance(value, torch.Tensor)
    }
    owner.admit(dispatch(metadata(stage=1, n=n)))
    # A cancelled successor drains without touching stale model logits.
    owner.logits = None
    final = owner.sample()
    before = getattr(first.get_output(), GR_WORKER_RESULT_ATTR)["session-0"]
    after = getattr(final.get_output(), GR_WORKER_RESULT_ATTR)["session-0"]
    assert before.dispatch_id == 0 and not before.finished and before.produced_token_count == 1
    assert after.dispatch_id == 1 and after.finished and after.produced_token_count == 0
    assert after.terminal_result is None
    for name, value in snapshot.items():
        torch.testing.assert_close(getattr(state, name), value, rtol=0, atol=0)
    release(owner)
    state.reset(owner.binding.state_row)
    assert not state.is_finished[owner.binding.state_row]
    assert not state.is_initialized[owner.binding.state_row]
    state_row = owner.binding.state_row
    for name, value in snapshot.items():
        current = getattr(state, name)
        torch.testing.assert_close(current[:state_row], value[:state_row], rtol=0, atol=0)
        torch.testing.assert_close(current[state_row + 1 :], value[state_row + 1 :], rtol=0, atol=0)


@pytest.mark.l2
@pytest.mark.parametrize("cancelled", [False, True])
@torch.inference_mode()
def test_v2_runtime_cleanup_preserves_unconsumed_receipt(cancelled):
    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import close_v2_runtime

    owner = runtime(n=3 if cancelled else 1, hooks_cls=CudaStageHooksV2)
    worker = make_native_v2_worker(list(range(7)))
    worker._beam_sessions = owner.worker._beam_sessions
    worker._gr_gpu_stage_runner = owner
    generation = get_v2_runtime(worker)
    generation.inputs = owner.inputs
    owner.worker = worker
    owner.hooks = CudaStageHooksV2(worker)
    owner.admit(dispatch(metadata(n=3 if cancelled else 1)))
    owner.logits = torch.zeros((1, 6), device="cuda", dtype=torch.float16)
    receipt = owner.sample()
    if cancelled:
        owner.cancel(owner.binding)
    with pytest.raises(RuntimeError, match="output-consumer drain"):
        close_v2_runtime(worker)
    assert get_v2_runtime(worker) is generation
    assert owner.inputs is generation.inputs
    output = receipt.get_output()
    if not owner.closed:
        release(owner)
    assert owner.closed and not any(owner.control_busy)
    close_v2_runtime(worker)
    assert not hasattr(worker, "_gr_v2_runtime")
    assert receipt.get_output() is output
