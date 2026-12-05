# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project


from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch.fx import symbolic_trace
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.config.utils import Range

from vllm_gr.platforms.npu import compilation
from vllm_gr.platforms.npu.model_runner import AscendModelRunner
from vllm_gr.platforms.npu.platform import AscendPlatform

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_platform_uses_native_compilation_without_acl_graph() -> None:
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            worker_cls="auto",
        ),
        cache_config=SimpleNamespace(user_specified_block_size=False, block_size=128),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=None,
            backend=AscendPlatform.get_compile_backend(),
            use_inductor_graph_partition=False,
            splitting_ops=[],
        ),
    )
    AscendPlatform.apply_config_platform_defaults(config)
    AscendPlatform.check_and_update_config(config)
    assert config.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert config.compilation_config.splitting_ops == list(compilation.SPLITTING_OPS)
    assert AscendPlatform.opaque_attention_op()
    assert AscendPlatform.get_compile_backend() == compilation.COMPILER_PATH
    assert AscendPlatform.get_pass_manager_cls() == compilation.PASS_MANAGER_PATH


@pytest.fixture  # type: ignore[misc]
def vendor(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[Any]]:
    observed = []

    class Compiled:
        def __init__(self, gm: Any) -> None:
            self.gm = gm

        def __call__(self, *args: Any) -> Any:
            return self.gm(*args)

        def get_code(self) -> str:
            return "vendor generated python artifact"

    class FxCompiler:
        def _get_compiled_gm(self, gm: Any, example_inputs: list[Any]) -> Any:
            gm.recompile()
            return Compiled(gm)

    def get_backend(*, compiler_config: Any) -> Callable[..., Any]:
        observed.append(vars(compiler_config))
        return lambda gm, inputs: FxCompiler()._get_compiled_gm(gm, inputs)

    def load_artifacts(artifacts: Any) -> Callable[..., Any]:
        assert artifacts.py_code == "vendor generated python artifact"
        return lambda x: (x + 1,)

    nge = SimpleNamespace(CompilerConfig=SimpleNamespace, get_npu_backend=get_backend)
    nfx = SimpleNamespace(
        _NpuFxCompiler=FxCompiler,
        _CompiledFxArtifacts=SimpleNamespace,
        _CompiledFxGraph=SimpleNamespace(load_artifacts=load_artifacts),
    )
    monkeypatch.setattr(compilation, "_backend_artifacts", lambda: (nge, nfx))
    return FxCompiler, observed


def test_compiler_caches_vendor_artifact_and_keeps_live_inputs(
    tmp_path: Path, vendor: tuple[Any, list[Any]]
) -> None:
    fx_type, observed = vendor
    original = fx_type._get_compiled_gm
    compiler = compilation.AscendCompiler()
    compiler.initialize_cache(str(tmp_path))
    graph = symbolic_trace(lambda x: x + 1)
    x = torch.arange(4.0)
    fn, handle = compiler.compile(graph, [x], {}, Range(start=1, end=4), "fragment")
    assert handle == ("fragment", str(tmp_path / "fragment.py"))
    assert fx_type._get_compiled_gm is original
    assert observed == [compilation.COMPILER_OPTIONS]
    assert torch.equal(fn(x), x + 1)
    loaded = compiler.load(handle, graph, [x], 0, Range(start=1, end=4))
    # Reuse the cache with different data: no frozen weight/input values.
    assert torch.equal(loaded(x + 10), x + 11)


def test_compiler_cache_can_be_disabled(tmp_path: Path, vendor: tuple[Any, list[Any]]) -> None:
    compiler = compilation.AscendCompiler()
    compiler.initialize_cache(str(tmp_path), disable_cache=True)
    graph = symbolic_trace(lambda x: x + 1)
    x = torch.ones(3)
    fn, handle = compiler.compile(graph, [x], {}, Range(start=1, end=4), "fragment")
    assert handle is None
    assert not (tmp_path / "fragment.py").exists()
    assert torch.equal(fn(x), x + 1)


def test_profile_run_warms_max_and_explicit_compile_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=32),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=2),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE, compile_sizes=[1, 8, 8, 64]
        ),
    )
    runner = AscendModelRunner(config, torch.device("cpu"))
    sizes: list[int] = []
    monkeypatch.setattr(runner, "_profile_tokens", sizes.append)
    runner.profile_run()
    assert sizes == [64, 1, 8]
    config.compilation_config.mode = CompilationMode.NONE
    sizes.clear()
    runner.profile_run()
    assert sizes == [64]


def test_fixed_compile_range_preserves_concrete_fake_tensor_geometry() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    source = FakeTensorMode(shape_env=ShapeEnv())
    with source:
        value = torch.empty(17, 11).as_strided((7, 9), (11, 1), 2)

    target = FakeTensorMode(shape_env=ShapeEnv())
    with target:
        fixed = compilation._normalize_inputs([value], Range(start=2, end=2))[0]
        assert fixed.fake_mode is target
        geometry = (*fixed.shape, *fixed.stride(), fixed.storage_offset())
        assert all(type(dim) is int for dim in geometry)
        assert geometry == (7, 9, 11, 1, 2)

    dynamic_target = FakeTensorMode(shape_env=ShapeEnv())
    with dynamic_target:
        dynamic = compilation._normalize_inputs([value], Range(start=1, end=8))[0]
        assert dynamic.fake_mode is dynamic_target
        assert isinstance(dynamic.shape[0], torch.SymInt)


def test_post_grad_manager_accepts_vendor_hook_contract() -> None:
    from vllm.compilation.passes.inductor_pass import pass_context

    manager = compilation.AscendPassManager()
    graph = symbolic_trace(lambda x: x + 1)
    observed = []

    # The hook receives (gm, example_inputs, compiler_config) from npugraph_ex.
    # Use a real callable pass while preserving the native compile_range.
    class Pass:
        def is_applicable_for_range(self, selected: Range) -> bool:
            return cast(bool, selected.is_single_size())

        def __call__(self, fx_graph: Any) -> None:
            observed.append(fx_graph)

    manager.add(Pass())
    with pass_context(Range(start=2, end=2)):
        assert manager(graph, [torch.ones(2)], SimpleNamespace()) is graph
    assert observed == [graph.graph]
