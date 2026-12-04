# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""ROCm platform extensions for GR.

ROCm tensors report ``device.type == "cuda"`` and vLLM's ROCm platform exposes
HIP through the ``torch.cuda`` API, so the CUDA Worker, ModelRunner V2, Beam
primitives and constraint kernels are shared. This class inherits the native
``RocmPlatform`` for hardware methods and reuses the CUDA GR methods. What
differs lives in this package: discovery, the accepted vLLM versions, and the
attention backend (``attention.py``) built on the ROCm FlashAttention adapter
(``flash_attn.py``). ModelRunner V2 is the only runner ROCm supports.
"""

from __future__ import annotations

from importlib import import_module
from typing import cast

from vllm.platforms.rocm import RocmPlatform

from ..compat import SUPPORTED_ROCM_VLLM_VERSION_RANGE, check_vllm_runtime_range
from ..cuda.platform import CudaGRPlatform
from ..interface import BeamAttentionExecution, GRPlatform


class RocmGRPlatform(GRPlatform, RocmPlatform):
    native_platform_type = RocmPlatform
    backend_id = "rocm"
    beam_attention_backend_cls = "vllm_gr.platforms.rocm.attention.RocmBeamAttentionBackend"
    canonical_constraint_backend = CudaGRPlatform.canonical_constraint_backend
    # ModelRunner V2 is the only runner ROCm supports.
    default_use_v2_model_runner = True
    default_worker_decision = CudaGRPlatform.default_worker_decision
    supports_unconstrained = CudaGRPlatform.supports_unconstrained
    supports_dynamic_width = CudaGRPlatform.supports_dynamic_width
    # The fused short-suffix kernel needs NVIDIA Gluon; ROCm keeps the generic cascade.
    supports_short_suffix_attention = False

    # ROCm uses the CUDA-placement Worker and graphs.
    get_gr_worker_cls = CudaGRPlatform.get_gr_worker_cls
    get_prefill_graph_runner_class = CudaGRPlatform.get_prefill_graph_runner_class

    def check_and_update_gr_config(self, config) -> None:
        from vllm_gr.config import GRAttentionBackend, GRConfig

        gr = GRConfig.from_vllm_config(config)
        if (
            gr.beam_max_width is not None or gr.attention_backend is GRAttentionBackend.CUSTOM
        ) and not getattr(config, "use_v2_model_runner", False):
            raise ValueError("ROCm GR requires ModelRunner V2; set VLLM_USE_V2_MODEL_RUNNER=1")
        CudaGRPlatform.check_and_update_gr_config(self, config)

    def get_attention_execution(self) -> BeamAttentionExecution:
        return cast(BeamAttentionExecution, import_module("vllm_gr.platforms.rocm.attention"))

    def check_environment(self) -> dict[str, str]:
        report = check_vllm_runtime_range(SUPPORTED_ROCM_VLLM_VERSION_RANGE)
        report["platform"] = "rocm"
        return report
