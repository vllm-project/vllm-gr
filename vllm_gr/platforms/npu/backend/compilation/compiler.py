# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""vLLM piecewise model compilation using torch-npu's optimized FX backend.

The npugraph_ex compiler optimizes FX fragments without capturing ACL graphs.
The native attention and MoE execution boundaries remain opaque.
"""

from __future__ import annotations

import copy
import hashlib
from importlib import metadata
from pathlib import Path
from typing import Any

import torch
from torch._guards import detect_fake_mode
from torch._inductor.compile_fx import graph_returns_tuple, make_graph_return_tuple
from vllm.compilation.compiler_interface import CompilerInterface

COMPILER_PATH = "vllm_gr.platforms.npu.backend.compilation.compiler.AscendCompiler"
PASS_MANAGER_PATH = "vllm_gr.platforms.npu.backend.compilation.pass_manager.AscendPassManager"
SPLITTING_OPS = (
    "vllm::unified_attention_with_output",
    "vllm::unified_kv_cache_update",
    "vllm::moe_forward",
    "vllm::moe_forward_shared",
)
# Keep parameters as graph inputs, including after native in-place reload.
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
SUPER_KERNEL_OPTIONS = {"dcci_after_kernel_end": [".*"]}


def compiler_options(vllm_config):
    additional = getattr(vllm_config, "additional_config", None) or {}
    options = additional.get("ascend_gr", {})
    result: dict[str, Any] = dict(COMPILER_OPTIONS)
    if options.get("enable_static_kernel", False):
        result["static_kernel_compile"] = True
        result["_vllm_aclnn_static_kernel_sym_range"] = list(
            vllm_config.compilation_config.cudagraph_capture_sizes or ()
        )
    if options.get("enable_super_kernel", False):
        result["super_kernel_optimize"] = True
        result["super_kernel_optimize_options"] = SUPER_KERNEL_OPTIONS
    return result


def _triton_ascend_version():
    try:
        return metadata.version("triton-ascend")
    except metadata.PackageNotFoundError:
        return None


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
    # Distinguish this JIT-only backend from previously persisted FX handles.
    name = "ascend_npugraph_ex_jit"

    def compile_factors(self, vllm_config):
        import torch_npu
        from torch_npu.utils import get_cann_version

        fusion_sources = {
            name: hashlib.sha256(source.read_bytes()).hexdigest()
            for name, source in (
                ("qkv_fusion.py", Path(__file__).with_name("qkv_fusion.py")),
                ("ops/qkv_kernel.py", Path(__file__).parents[1] / "ops/triton/qkv_kernel.py"),
            )
        }
        self._options = compiler_options(vllm_config)
        return {
            "torch_npu": torch_npu.__version__,
            "triton_ascend": _triton_ascend_version(),
            "qkv_fusion_sources": fusion_sources,
            "cann": get_cann_version("CANN"),
            "compiler_options": self._options,
        }

    def compile(self, graph, example_inputs, compiler_config, compile_range, key=None):
        import npugraph_ex

        config = npugraph_ex.CompilerConfig()
        for name, value in getattr(self, "_options", COMPILER_OPTIONS).items():
            setattr(config, name, value)
        manager = compiler_config.get("post_grad_custom_post_pass")
        if manager is not None and manager.passes:
            config.post_grad_custom_post_pass = manager

        # Isolate FX rewrites without cloning parameters or persistent buffers.
        original = graph
        graph = torch.fx.GraphModule(original, copy.deepcopy(original.graph))
        graph.meta = original.meta.copy()
        example_inputs = _normalize_inputs(example_inputs, compile_range)
        backend = npugraph_ex.get_npu_backend(compiler_config=config)
        return _tuple_backend(graph, example_inputs, backend), None
