# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the shared dispatch and sampling wrappers without a vendor device."""

import sys
from runpy import run_path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.beam_requests import make_batch_request
from tests.helpers.paths import REPO_ROOT
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_RESULT_ATTR,
    GRDeviceStateRef,
    GRRetireMetadata,
    GRStageKind,
    GRStageMetadata,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def runner(monkeypatch: pytest.MonkeyPatch) -> Any:
    class NativeRunner:
        load_model = Mock()
        execute_model = Mock()
        sample_tokens = Mock()
        shutdown = Mock()

    for module_name, symbol, value in (
        ("vllm_mlu.model_executor.models.sp_utils", "set_sp_forward_context", Mock()),
        ("vllm_mlu.v1.worker.gpu.model_runner", "MLUModelRunner", NativeRunner),
    ):
        module = ModuleType(module_name)
        setattr(module, symbol, value)
        monkeypatch.setitem(sys.modules, module_name, module)
    from vllm.v1 import outputs

    class VendorOutput(outputs.ModelRunnerOutput):  # type: ignore[misc]
        # The paired 0.34 runtime allows dynamic receipt attributes.
        pass

    with monkeypatch.context() as vendor:
        vendor.setattr(outputs, "ModelRunnerOutput", VendorOutput)
        source = run_path(
            str(REPO_ROOT / "vllm_gr/v1/worker/mlu/model_runner.py"),
            run_name="vllm_gr.v1.worker.mlu._test_model_runner",
        )
    result = source["MLUGRModelRunner"]()
    result._gr_ready = True
    result.device = torch.device("cpu")
    result._prompt_block_ids = Mock(return_value=torch.tensor([0]))
    result._gr_attention_execution = Mock()
    result.finish_requests = Mock()
    result.free_states = Mock()
    monkeypatch.setattr(torch, "mlu", SimpleNamespace(current_stream=Mock()), raising=False)
    return result


def _prefill(session_id: str, generation: int) -> SimpleNamespace:
    request = make_batch_request(request_id=session_id)
    stage = GRStageMetadata(
        session_id=session_id,
        dispatch_id=0,
        stage_index=0,
        kind=GRStageKind.PREFILL,
        decode_step=None,
        is_last_stage=False,
        input_device_state=None,
        output_device_state=GRDeviceStateRef(session_id, 0),
        beam_params=request.beam_params,
        output_options=request.output_options,
        num_prompt_tokens=3,
        session_init=request,
        owner_generation=generation,
        request_ids=(session_id,),
        num_prompt_tokens_by_request=(3,),
    )
    return SimpleNamespace(
        gr_stage_metadata={session_id: stage},
        num_scheduled_tokens={session_id: 3},
        total_num_scheduled_tokens=3,
        scheduled_new_reqs=[],
        finished_req_ids=set(),
    )


def _retirement(session_id: str, generation: int, retire_id: int) -> SimpleNamespace:
    return SimpleNamespace(
        gr_retire_metadata=GRRetireMetadata(session_id, generation, retire_id),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_new_reqs=[],
        finished_req_ids={session_id},
    )


def test_shutdown_rejects_subsequent_gr_dispatch(runner: Any) -> None:
    runner._prefill_logits = Mock(return_value=torch.zeros(1, 8))
    assert runner.execute_model(_prefill("active", 1)) is None
    assert runner._gr_pending_stage_sample is True
    runner.constraint_backend = Mock()
    constraint_backend = runner.constraint_backend

    runner.shutdown()

    assert runner._gr_ready is False
    assert runner._gr_pending_stage_sample is False
    assert runner._gr_owner is None
    assert runner._gr_attention_execution is None
    constraint_backend.close.assert_called_once_with()
    with pytest.raises(RuntimeError, match="GR stage received before model initialization"):
        runner.execute_model(_prefill("after-shutdown", 2))


@pytest.mark.parametrize("sample_first", [False, True])  # type: ignore[misc]
def test_failed_prefill_retires_in_either_order_and_accepts_next_session(
    runner: Any, sample_first: bool
) -> None:
    error = RuntimeError("injected Prefill failure")
    runner._prefill_logits = Mock(side_effect=[error, torch.zeros(1, 8)])
    with pytest.raises(RuntimeError, match="injected Prefill failure"):
        runner.execute_model(_prefill("failed", 4))
    assert runner._gr_pending_stage_sample is error
    assert runner._gr_owner.last_stage.session_id == "failed"

    if sample_first:
        with pytest.raises(RuntimeError, match="injected Prefill failure"):
            runner.sample_tokens()
        assert runner._gr_pending_stage_sample is False
        assert runner._gr_failed_stage_owner is None

    for session, generation in (("failed", 3), ("another", 4)):
        with pytest.raises(ValueError, match="retirement"):
            runner.execute_model(_retirement(session, generation, 1))
    runner._gr_attention_execution.reset.assert_not_called()
    assert runner._gr_owner is not None

    retire = _retirement("failed", 4, 1)
    assert getattr(runner.execute_model(retire), GR_RETIRE_RESULT_ATTR).released
    assert getattr(runner.execute_model(retire), GR_RETIRE_RESULT_ATTR).released
    runner._gr_attention_execution.reset.assert_called_once_with()
    assert runner._gr_owner is None
    assert runner._gr_pending_stage_sample is False
    assert runner._gr_failed_stage_owner is None

    assert runner.execute_model(_prefill("next", 5)) is None
    next_owner = getattr(runner, "_gr_owner")
    assert next_owner.last_stage.session_id == "next"
    assert runner._gr_pending_stage_sample is True

    next_retire = _retirement("next", 5, 2)
    with pytest.raises(ValueError, match="pending sample"):
        runner.execute_model(next_retire)
    runner._gr_attention_execution.reset.assert_called_once_with()
    assert getattr(runner, "_gr_owner") is next_owner

    runner.sample_gr_stage = Mock()
    runner.sample_tokens()
    runner.sample_gr_stage.assert_called_once_with()
    assert getattr(runner.execute_model(next_retire), GR_RETIRE_RESULT_ATTR).released
    assert runner._gr_attention_execution.reset.call_count == 2
