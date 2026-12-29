# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: ignore-errors

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import regex as re
import yaml

from tests.helpers.native_platform import native_platform
from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform


def _parameter_names(callable_obj: object) -> list[str]:
    return list(inspect.signature(callable_obj).parameters)


def test_patch_inventories_are_aligned_and_complete() -> None:
    inventory = yaml.safe_load(Path("docs/design/patch_inventory.yaml").read_text(encoding="utf-8"))
    patches = inventory["patches"]
    patch_ids = [patch["id"] for patch in patches]
    required_fields = {
        "owner",
        "scope",
        "backend_id",
        "installer",
        "activation",
        "validator_or_test",
        "process_roles",
        "removal_condition",
    }

    retired_ids = [patch["id"] for patch in inventory["retired_patches"]]
    assert len(patch_ids) == len(set(patch_ids))
    assert len(retired_ids) == len(set(retired_ids))
    assert set(patch_ids).isdisjoint(retired_ids)
    assert all(re.fullmatch(r"GR-PATCH-\d{3}", patch_id) for patch_id in patch_ids + retired_ids)
    assert all(required_fields <= patch.keys() for patch in patches)

    runtime_inventory = Path("docs/design/runtime_patch_inventory.md").read_text(encoding="utf-8")
    runtime_ids = re.findall(r"^### (GR-PATCH-\d{3})", runtime_inventory, re.MULTILINE)
    assert runtime_ids == patch_ids
    for patch in patches:
        section = runtime_inventory.split(f"### {patch['id']}", 1)[1].split("\n### ", 1)[0]
        backend_id = patch["backend_id"] or "null"
        assert f"Scope: `{patch['scope']}`; backend ID: `{backend_id}`" in section


class _SyntheticAscendPlatform(AscendGRPlatform.native_platform_type):
    pass


@pytest.mark.l1
@pytest.mark.parametrize("backend_id", ["cuda", "rocm", "ascend"])
def test_common_and_selected_platform_patch_ownership_is_unique(
    monkeypatch: pytest.MonkeyPatch, backend_id: str
) -> None:
    import vllm.platforms

    from vllm_gr.patch import CORE_PATCH_IDS
    from vllm_gr.platforms import get_current_gr_platform
    from vllm_gr.platforms.compat import SUPPORTED_VLLM_VERSION

    inventory = yaml.safe_load(Path("docs/design/patch_inventory.yaml").read_text(encoding="utf-8"))
    patches = inventory["patches"]
    assert all(
        (p["scope"] == "core" and p["backend_id"] is None)
        or (p["scope"] == "backend" and p["backend_id"] in {"cuda", "ascend", "mlu"})
        for p in patches
    )
    platforms = {
        "cuda": native_platform("CUDA", "cuda"),
        "rocm": native_platform("ROCM", "cuda"),
        "ascend": _SyntheticAscendPlatform(),
    }
    monkeypatch.setattr(vllm.platforms, "current_platform", platforms[backend_id])
    assert get_current_gr_platform().backend_id == backend_id
    core_ids = {p["id"] for p in patches if p["scope"] == "core"}
    # The ROCm platform reuses the CUDA Worker and owns no separate hooks.
    owner = {"rocm": "cuda"}.get(backend_id, backend_id)
    backend_ids = {p["id"] for p in patches if p["backend_id"] == owner}
    assert set(CORE_PATCH_IDS) == core_ids
    # Every shipped GPU platform records its runtime pin next to the hooks it runs.
    assert inventory["current_runtime"][backend_id if backend_id != "ascend" else "npu"][
        "vllm"
    ] == (SUPPORTED_VLLM_VERSION)
    # Ownership is documented where the retained compatibility hook is installed.
    # Platform selection no longer carries a second list of patch identifiers.
    assert core_ids.isdisjoint(backend_ids)
    for item in patches:
        for path in item["owner"].split(", "):
            if " and " not in path and path.startswith("vllm_gr/") and path.endswith(".py"):
                assert Path(path).is_file(), path


def test_engine_core_method_contracts() -> None:
    from vllm.config import ParallelConfig
    from vllm.v1.engine import core
    from vllm.v1.engine.core import EngineCoreProc

    assert callable(ParallelConfig.reconfigure_for_independent_dp_rank)
    assert callable(core.get_watch_dog) and callable(core.start_watch_dog)
    assert callable(core.SignalCallback)
    assert callable(EngineCoreProc._reject_add_in_shutdown)
    assert core.EngineShutdownState.RUNNING != core.EngineShutdownState.REQUESTED

    assert hasattr(EngineCoreProc, "process_input_sockets")
    assert hasattr(EngineCoreProc, "run_engine_core")

    process_params = _parameter_names(EngineCoreProc.process_input_sockets)
    assert process_params[0] == "self"

    run_signature = inspect.signature(EngineCoreProc.run_engine_core)
    assert run_signature.parameters["dp_rank"].default == 0
    assert run_signature.parameters["local_dp_rank"].default == 0


@pytest.mark.l1
def test_core_hot_update_utility_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import Future
    from unittest.mock import Mock

    from vllm.v1.engine.core import EngineCoreProc

    from vllm_gr.v1.engine import hot_update

    assert _parameter_names(EngineCoreProc.pause_scheduler) == [
        "self",
        "mode",
        "clear_cache",
        "reset_connector",
        "reset_mm_cache",
    ]
    assert _parameter_names(EngineCoreProc.resume_scheduler) == ["self"]

    from vllm_gr.v1.engine.core_proc import GREngineCoreProc

    for name in ("service_status", "pause", "resume", "reload_trie"):
        assert getattr(GREngineCoreProc, name) is getattr(hot_update, name)
    assert GREngineCoreProc.resume_scheduler is EngineCoreProc.resume_scheduler
    core = object.__new__(GREngineCoreProc)
    pending = Future()
    native_pause_call = Mock(return_value=pending)
    native_resume_call = Mock()
    monkeypatch.setattr(core, "pause_scheduler", native_pause_call)
    monkeypatch.setattr(core, "resume_scheduler", native_resume_call)
    assert core.pause() is pending
    native_pause_call.assert_called_once_with(mode="wait", clear_cache=True)
    assert not pending.done()
    pending.set_result(None)
    assert core.resume() == {"ok": True}
    native_resume_call.assert_called_once_with()


@pytest.mark.l1
@pytest.mark.parametrize("mode", ["keep", "wait", "abort"])
def test_user_pause_preserves_native_cache_and_admission_policy(mode: str) -> None:
    from concurrent.futures import Future
    from queue import Queue
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.core.sched.interface import PauseState
    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine.core import CheckpointState, EngineShutdownState
    from vllm.v1.request import RequestStatus

    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.v1.core.sched.beam_session import GRSessionStatus
    from vllm_gr.v1.engine.core_proc import GREngineCoreProc
    from vllm_gr.v1.engine.wire import register_engine_core_request_types

    register_engine_core_request_types()
    # Exercise native pause_generation, its idle callback and resume without a model.
    core = object.__new__(GREngineCoreProc)
    core._checkpoint_state = CheckpointState.RUNNING
    core._kv_cache_reclaimable = False
    core._idle_state_callbacks = []
    core.reject_new_requests = False
    core.scheduler = Mock(_gr_v1_sessions={})
    core.scheduler.finish_requests.return_value = []
    core.has_work = Mock(return_value=mode == "wait")
    core.vllm_config = SimpleNamespace(aux_output_config=SimpleNamespace(enabled=False))
    core.model_executor = Mock()
    core.model_executor.vllm_config.cache_config.enable_extensible_kv_cache = False
    core.reset_prefix_cache = Mock(return_value=True)
    core.reset_mm_cache = Mock()
    core.reset_encoder_cache = Mock()

    if mode == "keep":
        core.scheduler._gr_v1_sessions["active"] = SimpleNamespace(status=GRSessionStatus.RUNNING)
        with pytest.raises(ValueError, match="clear_cache=False"):
            core.pause_generation(mode, clear_cache=True)
        core.scheduler.set_pause_state.assert_not_called()
        core.reset_prefix_cache.assert_not_called()
        assert not core.reject_new_requests
        assert core.pause_generation(mode, clear_cache=False) is None
        core.reset_mm_cache.assert_not_called()
        core.reset_prefix_cache.assert_not_called()
        core.resume_scheduler()
        core.scheduler.set_pause_state.reset_mock()
        core.scheduler._gr_v1_sessions.clear()

    pending = core.pause_generation(mode, clear_cache=True)
    assert core.reject_new_requests is (mode != "keep")
    core.scheduler.set_pause_state.assert_called_once_with(
        PauseState.PAUSED_ALL if mode == "keep" else PauseState.PAUSED_NEW
    )
    if mode != "keep":
        core.shutdown_state = EngineShutdownState.RUNNING
        core.output_queue = Queue()
        batch = make_batch_request()
        core._handle_client_request(EngineCoreRequestType.SUBMIT_GR_SESSION, batch)
        _, result = core.output_queue.get_nowait()
        (output,) = result.outputs
        assert output.request_id == batch.batch_id
        assert output.error.code == "engine_paused" and output.error.retryable
        assert output.kv_transfer_params["gr_batch_result"].failure.code == "engine_paused"
        assert not core.scheduler._gr_v1_sessions
    if mode == "abort":
        core.scheduler.finish_requests.assert_called_once_with(None, RequestStatus.FINISHED_ABORTED)
    else:
        core.scheduler.finish_requests.assert_not_called()
    if mode == "wait":
        assert isinstance(pending, Future) and not pending.done()
        core.reset_prefix_cache.assert_not_called()
        core.has_work.return_value = False
        core._notify_idle_state_callbacks()
        assert pending.result(timeout=1) is None
    else:
        assert pending is None
    core.reset_prefix_cache.assert_called_once_with(
        reset_running_requests=True, reset_connector=True
    )
    core.reset_encoder_cache.assert_called_once_with()
    assert core.reset_mm_cache.call_count == int(mode != "keep")
    core.resume_scheduler()
    assert not core.reject_new_requests
    core.scheduler.set_pause_state.assert_called_with(PauseState.UNPAUSED)


@pytest.mark.l1
def test_pause_guard_forwards_independent_reset_flags() -> None:
    from unittest.mock import Mock, patch

    from vllm.v1.engine.core import EngineCore, EngineCoreProc

    from vllm_gr.v1.engine.core import GREngineCore
    from vllm_gr.v1.engine.core_proc import GREngineCoreProc

    for cls, native in ((GREngineCore, EngineCore), (GREngineCoreProc, EngineCoreProc)):
        core = object.__new__(cls)
        core.scheduler = Mock()
        with patch.object(native, "pause_scheduler", autospec=True) as original:
            assert core.pause_scheduler("wait", True, False, True) is original.return_value
            original.assert_called_once_with(core, "wait", True, False, True)
            with pytest.raises(TypeError):
                core.pause_scheduler(reset_mm_caches=False)

            original.reset_mock()
            core.pause_scheduler(reset_mm_cache=False)
            original.assert_called_once_with(core, "abort", True, reset_mm_cache=False)


def test_scheduler_contracts() -> None:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_gr.v1.core.sched.gr_scheduler import GRAsyncScheduler, GRSchedulerMixin

    assert _parameter_names(Scheduler.schedule) == ["self", "throttle_prefills"]
    assert inspect.signature(Scheduler.schedule).parameters["throttle_prefills"].default is False
    for method in (
        "schedule",
        "_enqueue_waiting_request",
        "add_request",
        "finish_requests",
        "reset_prefix_cache",
        "update_from_output",
    ):
        assert _parameter_names(getattr(GRSchedulerMixin, method)) == _parameter_names(
            getattr(Scheduler, method)
        )
    assert GRAsyncScheduler.__module__ == "vllm_gr.v1.core.sched.gr_scheduler"
    assert not hasattr(SchedulerOutput, "__slots__")


def test_engine_args_descriptor_contracts() -> None:
    from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs

    from vllm_gr.engine.arg_utils import (
        create_engine_config,
        patch_create_engine_config,
    )

    patch_create_engine_config()
    assert EngineArgs.create_engine_config is create_engine_config
    for method in (
        EngineArgs.__init__,
        AsyncEngineArgs.__init__,
        EngineArgs.add_cli_args,
        EngineArgs.from_cli_args,
    ):
        assert method.__module__ == "vllm.engine.arg_utils"
    assert isinstance(inspect.getattr_static(EngineArgs, "add_cli_args"), staticmethod)
    assert EngineArgs.add_cli_args is object.__new__(EngineArgs).add_cli_args
    assert isinstance(inspect.getattr_static(EngineArgs, "from_cli_args"), classmethod)
    assert inspect.isfunction(inspect.getattr_static(EngineArgs, "create_engine_config"))


def test_attention_selector_contracts() -> None:
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )
    from vllm.v1.attention.selector import _cached_get_attn_backend

    parameters = inspect.signature(_cached_get_attn_backend).parameters
    assert list(parameters) == [
        "backend",
        "attn_selector_config",
        "num_heads",
        "_run_kv_cache_dtype",
    ]
    assert parameters["_run_kv_cache_dtype"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["_run_kv_cache_dtype"].default is None
    assert AttentionBackendEnum.CUSTOM is not None
    assert callable(register_backend)


def test_gpu_model_runner_private_method_contracts() -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    assert _parameter_names(Worker._make_model_runner) == ["self"]
    assert _parameter_names(GPUModelRunner.prepare_inputs) == [
        "self",
        "scheduler_output",
        "batch_req_state",
        "batch_desc",
        "num_active_loras",
    ]
    assert _parameter_names(GPUModelRunner.postprocess_num_computed_tokens) == [
        "self",
        "input_batch",
    ]


@pytest.mark.l1
def test_hstu_warmup_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.worker.gpu import warmup
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_gr.models.model.hstu import HSTUForCausalLM, HSTURankingModelState

    names = (
        "_warmup_kernels",
        "run_mixed_prefill_decode_warmup",
        "run_context_prefill_warmup",
    )
    for name in names:
        assert callable(getattr(warmup, name))
        monkeypatch.setattr(warmup, name, lambda execute_model: execute_model())
    monkeypatch.setattr(DefaultModelState, "__init__", lambda self: None)
    monkeypatch.setattr(DefaultModelState, "prepare_inputs", lambda self, batch, states: {})
    state = HSTURankingModelState()
    helpers = [getattr(warmup, name) for name in names]
    HSTURankingModelState()
    assert helpers == [getattr(warmup, name) for name in names]

    batch = SimpleNamespace(req_ids=["_warmup_0_"])
    states = SimpleNamespace(req_id_to_index={"_warmup_0_": 0})
    model = Mock()

    def execute_model() -> object:
        inputs = state.prepare_inputs(batch, states)
        return HSTUForCausalLM.forward(model, None, None, ranking_batch=None, **inputs)

    def assert_real_request_rejected() -> None:
        with pytest.raises(ValueError, match="requires ranking_batch"):
            execute_model()
        model._profile_ranking_forward.assert_not_called()

    assert_real_request_rejected()
    for helper in helpers:
        assert helper(execute_model) is model._profile_ranking_forward.return_value
        model._profile_ranking_forward.assert_called_once()
        model.reset_mock()
        assert_real_request_rejected()
        with pytest.raises(RuntimeError, match="warmup failed"):
            helper(Mock(side_effect=RuntimeError("warmup failed")))
        assert_real_request_rejected()


@pytest.mark.l1
def test_hstu_warmup_sampler_registration() -> None:
    from unittest.mock import Mock

    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_gr.models.model.hstu import HSTURankingModelState, _wrap_warmup

    state = object.__new__(HSTURankingModelState)
    state.mm_prefix_ranges = state.rope_state = state.prompt_embeds_state = None

    def register(params: SamplingParams) -> SamplingParams:
        # Exercise V2's registration order without allocating CUDA buffers.
        runner = Mock(model_state=state, is_last_pp_rank=True, pooling_runner=None)
        runner.req_states.req_id_to_index = {"_warmup_0_": 0}
        request = Mock(req_id="_warmup_0_", sampling_params=params)
        GPUModelRunner.add_requests(runner, Mock(scheduled_new_reqs=[request]))
        runner.sampler.add_request.assert_called_once_with(0, request.sampling_params)
        runner.prompt_logprobs_worker.add_request.assert_called_once_with(
            request.req_id, 0, request.sampling_params
        )
        return request.sampling_params

    warmup_register = _wrap_warmup(register)
    jit = SamplingParams.for_sampler_warmup()
    sizing = SamplingParams(temperature=0.0, max_tokens=2, prompt_logprobs=20)
    for params in (jit, sizing):
        greedy = warmup_register(params)
        assert greedy is not params
        assert greedy.max_tokens == params.max_tokens
        assert greedy.temperature == 0 and greedy.top_k <= 0 and greedy.top_p == 1
        assert greedy.min_p == 0 and greedy.min_tokens == 0
        assert greedy.logprobs is None and greedy.prompt_logprobs is None
        assert greedy.logit_bias is None and not greedy.bad_words_token_ids
        assert greedy.frequency_penalty == greedy.presence_penalty == 0
        assert greedy.repetition_penalty == 1 and greedy.watermarking is False
        assert register(params) is params  # Same ID outside the helper.
    assert jit.top_k == 50 and jit.logprobs == 5 and sizing.prompt_logprobs == 20


pytestmark = pytest.mark.cpu_test
