# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""vLLM piecewise model compilation using torch-npu's optimized FX backend.

The npugraph_ex compiler optimizes FX fragments without capturing ACL graphs.
The native attention and MoE execution boundaries remain opaque.
"""

from __future__ import annotations

import copy
import hashlib
import os
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

import torch
from torch._guards import detect_fake_mode
from torch._inductor.compile_fx import graph_returns_tuple, make_graph_return_tuple
from vllm.compilation.compiler_interface import CompilerInterface
from vllm.compilation.passes.inductor_pass import get_pass_context
from vllm.logger import init_logger

logger = init_logger(__name__)
COMPILER_PATH = "vllm_gr.platforms.npu.compilation.AscendCompiler"
PASS_MANAGER_PATH = "vllm_gr.platforms.npu.compilation.AscendPassManager"
SPLITTING_OPS = (
    "vllm::unified_attention_with_output",
    "vllm::unified_kv_cache_update",
    "vllm::moe_forward",
    "vllm::moe_forward_shared",
)
# Keep parameters as graph inputs, including after native in-place reload.
# Only the generated structural FX program is cached.
COMPILER_OPTIONS = {
    "force_eager": True,
    "pattern_fusion_pass": True,
    "frozen_parameter": False,
    "inplace_pass": False,
    "clone_input": False,
    "clone_output": False,
    "static_kernel_compile": False,
    "super_kernel_optimize": False,
}


class AscendPassManager:
    """Bridge vLLM's optional graph passes to npugraph_ex's post-grad hook."""

    def __init__(self):
        self.passes = []

    def configure(self, config):
        from .qkv_fusion import QkNormRopeFusionPass

        fusion = QkNormRopeFusionPass(config)
        if fusion.geometries:
            self.add(fusion)

    def add(self, pass_):
        self.passes.append(pass_)

    def __call__(self, gm, _example_inputs, _compiler_config):
        compile_range = get_pass_context().compile_range
        for pass_ in self.passes:
            if pass_.is_applicable_for_range(compile_range):
                pass_(gm.graph)
        gm.recompile()
        return gm


def _triton_ascend_version():
    try:
        return metadata.version("triton-ascend")
    except metadata.PackageNotFoundError:
        return None


def _backend_artifacts():
    # torch-npu exposes the bundled compiler lazily after its import.
    import npugraph_ex
    import torch_npu  # noqa: F401
    from npugraph_ex import npu_fx_compiler

    return npugraph_ex, npu_fx_compiler


def _tuple_backend(graph, example_inputs, backend):
    if not graph_returns_tuple(graph):
        return make_graph_return_tuple(graph, example_inputs, backend)
    return backend(graph, example_inputs)


def _normalize_inputs(example_inputs, compile_range):
    fake_mode = detect_fake_mode()
    if fake_mode is None:
        return example_inputs
    # vLLM creates concrete inputs in a separate FakeTensorMode for fixed
    # compile sizes. Re-faking them with dynamic shapes introduces symbols
    # for model weight dimensions that the vendor codegen cannot bind.
    static_shapes = True if compile_range.is_single_size() else None
    return [
        fake_mode.from_tensor(value, static_shapes=static_shapes)
        if isinstance(value, torch.Tensor)
        and hasattr(value, "fake_mode")
        and value.fake_mode is not fake_mode
        else value
        for value in example_inputs
    ]


class AscendCompiler(CompilerInterface):
    name = "ascend_npugraph_ex"

    def compile_factors(self, vllm_config):
        import torch_npu

        fusion_sources = {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("qkv_fusion.py", "ops/qkv_kernel.py")
        }
        return {
            "torch_npu": torch_npu.__version__,
            "triton_ascend": _triton_ascend_version(),
            "qkv_fusion_sources": fusion_sources,
            "cann": torch_npu.npu.utils.get_cann_version(),
            "compiler_options": COMPILER_OPTIONS,
            "cache_schema": 3,
        }

    def initialize_cache(self, cache_dir, disable_cache=False, prefix=""):
        self.cache_dir = Path(cache_dir)
        self.disable_cache = disable_cache

    def compile(self, graph, example_inputs, compiler_config, compile_range, key=None):
        nge, nfx = _backend_artifacts()
        config = nge.CompilerConfig()
        for name, value in COMPILER_OPTIONS.items():
            setattr(config, name, value)
        manager = compiler_config.get("post_grad_custom_post_pass")
        if manager is not None and manager.passes:
            config.post_grad_custom_post_pass = manager

        graph = copy.deepcopy(graph)
        example_inputs = _normalize_inputs(example_inputs, compile_range)
        backend = nge.get_npu_backend(compiler_config=config)
        path = (
            self.cache_dir / f"{key}.py"
            if key and hasattr(self, "cache_dir") and not self.disable_cache
            else None
        )
        if path is None:
            return _tuple_backend(graph, example_inputs, backend), None

        # Capture the vendor-generated portable FX code, using the same
        # _CompiledFxGraph artifact interface as the pinned reference.
        original = nfx._NpuFxCompiler._get_compiled_gm
        saved = False

        def compile_and_save(instance, gm, inputs):
            nonlocal saved
            compiled = original(instance, gm, inputs)
            code = compiled.get_code()
            # Triton wrapper indices are process-local and cannot be serialized.
            if isinstance(code, str) and "triton_kernel_wrapper" not in code:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_text(code, encoding="utf-8")
                temporary.replace(path)
                saved = True
            return compiled

        with patch.object(nfx._NpuFxCompiler, "_get_compiled_gm", compile_and_save):
            result = _tuple_backend(graph, example_inputs, backend)
        if saved:
            logger.info("Saved Ascend compiled FX artifact: %s", path)
        return result, (key, str(path)) if saved else None

    def load(self, handle, graph, example_inputs, graph_index, compile_range):
        key, filename = handle
        path = Path(filename)
        if not path.is_file():
            # Compilation cache files may have been evicted independently
            # of vLLM's index. Recompile the original graph on a miss.
            result, _ = self.compile(graph, example_inputs, {}, compile_range, key)
            return result
        _, nfx = _backend_artifacts()
        artifacts = nfx._CompiledFxArtifacts(py_code=path.read_text(encoding="utf-8"))
        compiled = nfx._CompiledFxGraph.load_artifacts(artifacts)
        logger.info("Loaded Ascend compiled FX artifact: %s", path)
        return _tuple_backend(copy.deepcopy(graph), example_inputs, lambda gm, inputs: compiled)
