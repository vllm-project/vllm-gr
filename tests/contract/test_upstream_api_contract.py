# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def"

"""Contract checks for the private upstream APIs patched by vllm-gr."""

from __future__ import annotations

import importlib.util
import inspect
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import pytest


def _innermost(target: Callable[..., object]) -> Callable[..., object]:
    """Follow wrapper chains down to the function that owns the real signature.

    ``inspect.unwrap`` only follows ``__wrapped__``, which well-behaved wrappers
    set via ``functools.wraps``. Some third-party wrappers installed at import
    time do not: vllm-ascend's profiling-chunk patch replaces
    ``EngineCore.__init__`` with a plain closing function
    (``def _patched_engine_core_init(self, *args, **kwargs)``) that only closes
    over ``original_init``. Importing ``vllm.entrypoints.launchers.cli_args``
    installs it as a module-level side effect, so whether these contract checks
    see the upstream signature depends on what ran earlier in the process.
    Resolve that shape too, so the contract stays order-independent and still
    describes the upstream API vllm-gr patches.
    """
    current = target
    for _ in range(10):
        wrapped = getattr(current, "__wrapped__", None)
        if wrapped is not None:
            current = wrapped
            continue
        try:
            nonlocals = inspect.getclosurevars(current).nonlocals
        except TypeError:
            break
        originals = [
            value
            for name, value in nonlocals.items()
            if name.startswith("original") and callable(value)
        ]
        if len(originals) != 1:
            break
        current = originals[0]
    return current


def _assert_parameter_prefix(
    target: Callable[..., object],
    expected: Sequence[str],
) -> None:
    parameters = list(inspect.signature(_innermost(target)).parameters)
    assert parameters[: len(expected)] == list(expected)


def test_vllm_core_patch_contract() -> None:
    from vllm.v1.attention.selector import _cached_get_attn_backend
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore, EngineCoreProc

    _assert_parameter_prefix(
        _cached_get_attn_backend,
        ("backend", "attn_selector_config", "num_heads", "_run_kv_cache_dtype"),
    )
    _assert_parameter_prefix(EngineCore.__init__, ("self", "vllm_config", "executor_class"))
    _assert_parameter_prefix(EngineCore._initialize_kv_caches, ("self", "vllm_config"))
    assert callable(EngineCoreProc.run_engine_core)
    assert {"dp_rank", "local_dp_rank"}.issubset(
        inspect.signature(EngineCoreProc.run_engine_core).parameters
    )
    _assert_parameter_prefix(Scheduler.schedule, ("self",))


def test_vllm_gpu_model_runner_patch_contract() -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    _assert_parameter_prefix(
        GPUModelRunner.execute_model,
        ("self", "scheduler_output", "intermediate_tensors"),
    )
    _assert_parameter_prefix(GPUModelRunner.sample_tokens, ("self", "grammar_output"))
    _assert_parameter_prefix(GPUModelRunner.capture_model, ("self", "profile_only"))


def test_vllm_serving_and_client_patch_contract() -> None:
    from vllm.engine.arg_utils import EngineArgs
    from vllm.entrypoints.generate.base.serving import GenerateBaseServing
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.openai.models.serving import OpenAIServingModels
    from vllm.logprobs import FlatLogprobs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import AsyncMPClient, InprocClient, SyncMPClient

    _assert_parameter_prefix(EngineArgs.add_cli_args, ("parser",))
    assert callable(EngineArgs.create_engine_config)
    assert callable(EngineArgs.from_cli_args)
    _assert_parameter_prefix(
        OpenAIServingModels.__init__,
        ("self", "engine_client", "base_model_paths", "lora_modules"),
    )
    assert callable(FlatLogprobs.append)
    assert isinstance(GenerateBaseServing, type)
    assert isinstance(ChatCompletionRequest, type)
    assert isinstance(CompletionRequest, type)
    assert isinstance(AsyncLLM, type)
    assert callable(AsyncMPClient._send_input)
    assert callable(SyncMPClient._send_input)
    assert callable(SyncMPClient.add_request)
    assert callable(InprocClient.add_request)


def test_sampling_patch_covers_both_openai_prompt_shapes(monkeypatch) -> None:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    from vllm_gr.entrypoints.openai.beam_search_patch import patch_sampling
    from vllm_gr.entrypoints.openai.protocol import to_beam_search_params

    monkeypatch.setattr(ChatCompletionRequest, "to_beam_search_params", None)
    monkeypatch.setattr(CompletionRequest, "to_beam_search_params", None)
    patch_sampling()

    assert ChatCompletionRequest.to_beam_search_params is to_beam_search_params
    assert CompletionRequest.to_beam_search_params is to_beam_search_params


def _cuda_runner(compilation_config: Any) -> SimpleNamespace:
    """Stub the runner around the native compilation and scheduler configs."""
    from vllm.config import DeviceConfig, SchedulerConfig, VllmConfig

    config = VllmConfig(
        device_config=DeviceConfig(device="cuda"),
        scheduler_config=SchedulerConfig.default_factory(max_num_seqs=4),
    )
    config.compilation_config = compilation_config
    config.model_config = SimpleNamespace(max_model_len=64)
    return SimpleNamespace(
        vllm_config=config,
        scheduler_config=config.scheduler_config,
        compilation_config=compilation_config,
        model_config=config.model_config,
    )


@pytest.mark.l1  # type: ignore[misc]
def test_vllm_cuda_graph_memory_profiling_contract() -> None:
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    runner = SimpleNamespace(
        cache_config=SimpleNamespace(enable_extensible_kv_cache=False),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        cudagraph_manager=SimpleNamespace(needs_capture=lambda: True),
        eplb=SimpleNamespace(suppress=nullcontext),
        model_state=SimpleNamespace(supports_mm_inputs=False),
        needs_cudagraph_capture=Mock(return_value=False),
    )
    assert GPUModelRunner.needs_cudagraph_capture(runner) is True

    # GR overrides needs_cudagraph_capture() to announce its Decode graphs. The
    # native profiler must ask that hook, or their memory is never reserved.
    runner.cudagraph_manager.needs_capture = lambda: False
    assert GPUModelRunner.profile_cudagraph_memory(runner) == 0
    runner.needs_cudagraph_capture.assert_called_with()


@pytest.mark.l1  # type: ignore[misc]
def test_vllm_cuda_prefill_graph_manager_contract(monkeypatch) -> None:
    import torch
    from vllm.config import CompilationConfig, CUDAGraphMode
    from vllm.v1.worker.gpu import cudagraph_utils as native

    from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
        GRPrefillCudaGraphManager,
        PrefillCapturePlan,
    )

    rank = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(native, "get_pp_group", lambda: rank)
    monkeypatch.setattr(native.current_platform, "get_global_graph_pool", lambda: None)
    # With no GR buckets set, GR takes the native sizes. It falls back to its own
    # defaults without an error when it cannot read that field.
    runner = _cuda_runner(CompilationConfig(prefill_cudagraph_capture_token_sizes=[3, 7]))
    runner.vllm_config.additional_config = {"vllm_gr": {"gr": {"prefill_token_buckets": None}}}
    runner.cudagraph_manager = native.ModelCudaGraphManager(
        runner.vllm_config,
        torch.device("cpu"),
        CUDAGraphMode.FULL_AND_PIECEWISE,
        {1: 4},
    )
    # GR writes these three. A rename would leave the native values active.
    assert runner.cudagraph_manager._max_full_descs_to_capture is None
    assert runner.cudagraph_manager._capture_mem_samples is None
    assert runner.cudagraph_manager._capture_descs

    manager = GRPrefillCudaGraphManager(runner, PrefillCapturePlan.for_runner(runner))

    assert manager.plan.buckets == (3, 7)
    assert manager._capture_descs == manager.plan.descriptors()
    assert manager.needs_capture()


@pytest.mark.l1  # type: ignore[misc]
def test_vllm_cuda_decode_forward_context_contract() -> None:
    import torch
    from vllm.config import CompilationConfig, CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, get_forward_context

    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    runner = _cuda_runner(CompilationConfig())
    runner.model = lambda **_: get_forward_context()
    rows = torch.arange(4)
    metadata, slots = {"layer": object()}, {"layer": rows}

    for capture, mode in ((True, CUDAGraphMode.FULL), (False, CUDAGraphMode.NONE)):
        # forward_hidden() imports these names and enters the context per dispatch.
        context = CudaStageHooksV2(runner).forward_hidden(rows, rows, metadata, slots, capture)
        assert context.attn_metadata is metadata
        assert context.slot_mapping is slots
        assert context.cudagraph_runtime_mode is mode
        assert context.batch_descriptor == BatchDescriptor(num_tokens=4, uniform=True)


@pytest.mark.l1  # type: ignore[misc]
def test_vllm_cuda_model_runner_output_contract() -> None:
    from vllm.v1.outputs import AsyncModelRunnerOutput

    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        AsyncGPUBeamOutput,
        AsyncGRRetireOutput,
    )
    from vllm_gr.v1.worker.outputs import GRModelRunnerOutput

    output = GRModelRunnerOutput(req_ids=["r0"], sampled_token_ids=[[0]])
    assert (output.req_ids, output.sampled_token_ids) == (["r0"], [[0]])

    assert callable(AsyncModelRunnerOutput.get_kv_connector_output)
    # A new abstract method would stop GR from building its async outputs.
    assert not AsyncGPUBeamOutput.__abstractmethods__
    assert not AsyncGRRetireOutput.__abstractmethods__


@pytest.mark.l1  # type: ignore[misc]
def test_vllm_cuda_attention_block_size_contract() -> None:
    import torch
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.kv_cache_interface import AttentionSpec

    from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionBackend

    # vLLM 0.36 asks per layer. The inherited query must reach GR's override,
    # because the native default accepts any block size.
    spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
    sizes = CudaBeamAttentionBackend.get_supported_kernel_block_sizes_for_layers(spec, ["layer"])
    assert sizes == [MultipleOf(16)]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("table", "expected"),
    [
        (True, {"emulate_precision_casts": True, "dynamic_scale_rblock": False}),
        (False, {"triton.persistent_reductions": False, "dynamic_scale_rblock": False}),
    ],
)
def test_vllm_cuda_inductor_config_contract(table, expected) -> None:
    import torch
    from vllm.config import CompilationConfig
    from vllm.config.compilation import CompilationMode

    from tests.helpers.gr_config import table_constraint
    from vllm_gr.config import GRAttentionBackend, GRConfig
    from vllm_gr.platforms.cuda_family import check_and_update_gr_config

    compilation = CompilationConfig(mode=CompilationMode.VLLM_COMPILE, backend="inductor")
    config = _cuda_runner(compilation).vllm_config
    config.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        enforce_eager=True,
        hf_config=SimpleNamespace(),
        hf_text_config=SimpleNamespace(model_type="qwen3"),
        quantization=None,
    )
    GRConfig(
        beam_max_width=128,
        attention_backend=GRAttentionBackend.CUSTOM,
        constraint=table_constraint() if table else None,
    ).write_to_vllm_config(config)

    check_and_update_gr_config(config)

    options = compilation.inductor_compile_config
    assert expected.items() <= options.items()
    # patch() rejects names that the pinned Torch Inductor does not define.
    with torch._inductor.config.patch({key: options[key] for key in expected}):
        pass


@pytest.mark.npu_test  # type: ignore[misc]
def test_vllm_ascend_model_runner_patch_contract() -> None:
    if importlib.util.find_spec("vllm_ascend") is None:
        pytest.skip("vllm-ascend is not installed")

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.worker import NPUWorker

    # The vendor owns device setup and constructs the runner. GR binds the
    # Beam subclass to that instance and delegates the ordinary request path.
    _assert_parameter_prefix(NPUWorker.init_device, ("self",))
    _assert_parameter_prefix(NPUWorker._make_model_runner, ("self",))
    _assert_parameter_prefix(NPUWorker.determine_available_memory, ("self",))
    _assert_parameter_prefix(NPUModelRunner.load_model, ("self", "load_dummy_weights"))
    _assert_parameter_prefix(
        NPUModelRunner.initialize_kv_cache,
        ("self", "kv_cache_config", "kv_cache_allocation_context"),
    )
    _assert_parameter_prefix(NPUModelRunner.capture_model, ("self", "profile_only"))
    _assert_parameter_prefix(
        NPUModelRunner.execute_model, ("self", "scheduler_output", "intermediate_tensors")
    )
    _assert_parameter_prefix(NPUModelRunner.sample_tokens, ("self", "grammar_output"))


pytestmark = pytest.mark.cpu_test
