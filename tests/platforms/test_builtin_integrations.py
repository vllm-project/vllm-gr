# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Contracts for the built-in CUDA and NPU integrations."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode

from tests.helpers.ascend_platform import AscendGRPlatform
from tests.helpers.cuda_platform import CudaGRPlatform
from tests.helpers.gr_config import table_constraint
from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.config.models import DeploymentOptions

cuda = CudaGRPlatform()
npu = AscendGRPlatform()


def test_cuda_integration_lazily_returns_platform_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs = ModuleType("vllm.envs")
    setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False)
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)

    gpu_attention = object()
    imported: list[str] = []

    def import_module(name: str) -> object:
        imported.append(name)
        return {
            "vllm_gr.v1.attention.backends.beam_attn_gpu": gpu_attention,
        }[name]

    monkeypatch.setattr(f"{CudaGRPlatform.__module__}.import_module", import_module)

    assert cuda.get_gr_worker_cls() == "vllm_gr.v1.worker.cuda.worker.CudaGRWorker"
    assert cuda.get_attention_execution() is gpu_attention
    assert imported == [
        "vllm_gr.v1.attention.backends.beam_attn_gpu",
    ]


@pytest.mark.l1  # type: ignore[misc]
def test_cuda_encoder_only_runner_uses_native_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        pytest.skip("CUDA native classes required")
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_gr.v1.worker.cuda.worker import CudaGRWorker

    worker = object.__new__(CudaGRWorker)
    worker.vllm_config = SimpleNamespace(is_mm_encoder_only=True)
    native_factory = mock.Mock()
    monkeypatch.setattr(Worker, "_make_model_runner", native_factory)
    assert worker._make_model_runner() is native_factory.return_value
    native_factory.assert_called_once_with()


def test_npu_integration_lazily_returns_platform_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    npu_runner = object()
    npu_attention = object()
    imported: list[str] = []

    def import_module(name: str) -> object:
        imported.append(name)
        return {
            "vllm_gr.v1.worker.npu.npu_model_runner_patch": npu_runner,
            "vllm_gr.v1.worker.npu.v2.ops.cascade": npu_attention,
        }[name]

    monkeypatch.setattr(f"{AscendGRPlatform.__module__}.import_module", import_module)

    assert npu.get_gr_worker_cls() == "vllm_gr.v1.worker.npu.worker.AscendGRWorker"
    assert npu.get_attention_execution() is npu_attention
    assert imported == [
        "vllm_gr.v1.worker.npu.v2.ops.cascade",
    ]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("mode", ["cascade", "xllm"])  # type: ignore[misc]
def test_ascend_binding_uses_resolved_decode_implementation(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from vllm_gr.platforms.ascend import decode

    monkeypatch.setattr(decode, "engine_mode", lambda config: mode)
    monkeypatch.setattr(
        f"{AscendGRPlatform.__module__}.import_module",
        lambda path: SimpleNamespace(is_available=lambda: True, __name__=path),
    )
    selected = npu.get_attention_execution()
    assert selected.__name__.endswith("ops.xattention" if mode == "xllm" else "ops.cascade")


def test_cuda_runtime_patch_is_noop() -> None:
    assert cuda.prepare_gr_engine() == 0


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("batch_sizes", "max_num_seqs", "prefill_enabled", "mode", "backend", "extensible"),
    [
        pytest.param((4,), 4, True, CUDAGraphMode.FULL, "CUSTOM", False, id="full-multi"),
        pytest.param((1,), 4, True, CUDAGraphMode.FULL, "CUSTOM", True, id="full-single"),
        pytest.param((4,), 4, False, CUDAGraphMode.FULL, "CUSTOM", True, id="prefill-disabled"),
        pytest.param((4,), 4, True, CUDAGraphMode.PIECEWISE, "CUSTOM", True, id="piecewise"),
        pytest.param((4,), 4, True, CUDAGraphMode.FULL, None, True, id="native-attention"),
        pytest.param((1, 2, 4), 1, True, CUDAGraphMode.FULL, "CUSTOM", True, id="capacity-one"),
        pytest.param((4,), 2, True, CUDAGraphMode.FULL, "CUSTOM", True, id="case-over-capacity"),
        pytest.param(
            (1, 2, 4), 2, True, CUDAGraphMode.FULL, "CUSTOM", False, id="case-at-capacity"
        ),
    ],
)
def test_cuda_prefill_cache_allocation(
    batch_sizes: tuple[int, ...],
    max_num_seqs: int,
    prefill_enabled: bool,
    mode: CUDAGraphMode,
    backend: str | None,
    extensible: bool,
) -> None:
    config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(enable_extensible_kv_cache=True),
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
        model_config=SimpleNamespace(enforce_eager=False),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )
    GRConfig(
        beam_max_width=128,
        attention_backend=GRAttentionBackend(backend) if backend is not None else None,
        deployment=DeploymentOptions(
            beam_batch_sizes=batch_sizes,
            prefill_graph_enabled=prefill_enabled,
        ),
    ).write_to_vllm_config(config)

    cuda.check_and_update_gr_config(config)

    assert config.cache_config.enable_extensible_kv_cache is extensible


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("model_type", "dtype", "table", "quantization", "use_default"),
    [
        ("qwen3", torch.bfloat16, True, None, True),
        ("qwen3", torch.bfloat16, False, None, False),
        ("qwen3", torch.float16, True, None, False),
        ("qwen3", torch.bfloat16, True, "fp8", False),
        ("llama", torch.bfloat16, True, None, False),
    ],
)
@pytest.mark.parametrize("explicit_precision", [False, True])  # type: ignore[misc]
def test_cuda_qwen3_table_beam_precision_default(
    model_type: str,
    dtype: torch.dtype,
    table: bool,
    quantization: str | None,
    use_default: bool,
    explicit_precision: bool,
) -> None:
    key = "emulate_precision_casts"
    options = {"combo_kernels": True}
    hf_config = SimpleNamespace()
    if explicit_precision:
        options[key] = False
        hf_config.head_dtype = "model"
    config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(enable_extensible_kv_cache=False),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.FULL,
            backend="inductor",
            inductor_compile_config=options,
        ),
        model_config=SimpleNamespace(
            dtype=dtype,
            hf_config=hf_config,
            hf_text_config=SimpleNamespace(model_type=model_type),
            enforce_eager=False,
            quantization=quantization,
        ),
    )
    GRConfig(
        beam_max_width=128,
        attention_backend=GRAttentionBackend.CUSTOM,
        constraint=table_constraint() if table else None,
    ).write_to_vllm_config(config)

    cuda.check_and_update_gr_config(config)

    if explicit_precision:
        assert options[key] is False
        assert hf_config.head_dtype == "model"
    elif use_default:
        assert options[key] is True
        assert hf_config.head_dtype == "float32"
    else:
        assert key not in options
        assert not hasattr(hf_config, "head_dtype")
    assert options["combo_kernels"] is True


def test_npu_runtime_patches_preserve_order_and_sum_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.ascend import config_patch, spawn_patch

    events = []

    def spawn() -> bool:
        events.append("spawn")
        return True

    monkeypatch.setattr(spawn_patch, "apply_npu_spawn_patch", spawn)
    monkeypatch.setattr(
        config_patch, "apply_engine_core_config_sanitizer", lambda cls: events.append("sanitize")
    )
    assert npu.prepare_gr_engine() == 1
    assert events == ["spawn", "sanitize"]


def test_cuda_environment_check_validates_platform_and_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.platforms import compat

    platforms = ModuleType("vllm.platforms")
    from tests.helpers.native_platform import native_platform

    monkeypatch.setattr(
        platforms, "current_platform", native_platform("CUDA", "cuda"), raising=False
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)

    report = {"vllm": "0.30.0"}
    check_versions = mock.Mock(return_value=report)
    monkeypatch.setattr(compat, "check_vllm_runtime", check_versions)

    assert cuda.check_environment() == {
        "vllm": "0.30.0",
        "platform": "cuda",
    }
    check_versions.assert_called_once_with()

    monkeypatch.setattr(
        platforms, "current_platform", native_platform("ROCM", "cuda"), raising=False
    )
    with pytest.raises(RuntimeError, match="requires the native CUDA platform"):
        cuda.check_environment()


pytestmark = pytest.mark.cpu_test
