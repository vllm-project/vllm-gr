# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run Ascend graph passes in the compiler post-grad hook."""

from __future__ import annotations

import torch
from vllm.compilation.passes.inductor_pass import get_pass_context


class AscendPassManager:
    """Bridge vLLM's optional graph passes to npugraph_ex's post-grad hook."""

    def __init__(self):
        self.passes = []

    def configure(self, config):
        from ..runtime.runtime import is_a2_soc

        # The fused QKV SIMD implementation is A2-specific. Other SoCs keep
        # the public layer operators rather than running an A2 kernel.
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_initialized() and not is_a2_soc(npu.get_soc_version()):
            return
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
