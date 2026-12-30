# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR settings shared by the platforms that place tensors on ``cuda`` (CUDA and ROCm).

This module imports neither ``vllm.platforms.cuda`` nor ``vllm.platforms.rocm``:
the upstream CUDA platform module needs vLLM's CUDA extension, which a CPU-only or
Ascend build does not have. A GR platform for one vendor must not pull in the other
vendor's native platform just to reuse these defaults.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.config.compilation import CompilationMode
from vllm_gr.platforms.interface import validate_fused_beam_decode_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

WORKER_CLS = "vllm_gr.v1.worker.cuda.worker.CudaGRWorker"
CANONICAL_CONSTRAINT_BACKEND = "cuda"
DEFAULT_WORKER_DECISION = True
SUPPORTS_UNCONSTRAINED = True
SUPPORTS_DYNAMIC_WIDTH = True


def check_and_update_gr_config(config: VllmConfig, platform_name: str = "CUDA") -> None:
    """Validate and finalize GR settings that CUDA-placement platforms share."""
    from vllm_gr.config import ConstraintMode, GRAttentionBackend, GRConfig
    from vllm_gr.models import model_features

    gr = GRConfig.from_vllm_config(config)
    validate_fused_beam_decode_platform(config, platform_name)
    if gr.enable_fused_beam_decode:
        if gr.attention_backend is not GRAttentionBackend.CUSTOM or gr.beam_max_width is None:
            raise ValueError(
                "Fused Beam decode requires the CUSTOM attention backend "
                "and a configured Beam width"
            )
    if gr.beam_sid_stage_vocab:
        raise ValueError("beam.sid_stage_vocab requires the Ascend NPU backend")
    if gr.beam_max_width is None or gr.attention_backend is not GRAttentionBackend.CUSTOM:
        return
    compilation = config.compilation_config
    model = config.model_config
    if (
        compilation.mode is CompilationMode.VLLM_COMPILE
        and compilation.backend == "inductor"
        and model.dtype == torch.bfloat16
        and model_features(model.hf_text_config.model_type).preserve_bf16_rounding
        and model.quantization is None
    ):
        if gr.constraint_config.mode is ConstraintMode.TABLE:
            # Keep eager BF16 rounding boundaries and preserve the order
            # of close constrained logits with FP32 projection output.
            compilation.inductor_compile_config.setdefault("emulate_precision_casts", True)
            if getattr(model.hf_config, "head_dtype", None) is None:
                model.hf_config.head_dtype = "float32"
        elif gr.constraint_config.mode is ConstraintMode.NONE:
            # Persistent tiling changes the Q/K RMSNorm reduction order.
            compilation.inductor_compile_config.setdefault("triton.persistent_reductions", False)
    if compilation.mode is not CompilationMode.NONE and compilation.backend == "inductor":
        # Keep the reduction order stable across independently compiled Beam engines.
        compilation.inductor_compile_config.setdefault("dynamic_scale_rblock", False)
