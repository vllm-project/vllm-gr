# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA platform extensions for GR."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.platforms.cuda import CudaPlatform, CudaPlatformBase

from .. import cuda_family, cuda_platform_plugin
from ..interface import GRPlatform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.models.beam_model_spec import BeamModelSpec
    from vllm_gr.v1.beam.admission import BeamExecutionMode


def validate_cuda_hybrid_beam_config(vllm_config: VllmConfig) -> None:
    from vllm_gr.config import GRAttentionBackend, GRConfig

    gr = GRConfig.from_vllm_config(vllm_config)
    if (
        vllm_config.device_config.device_type != "cuda"
        or getattr(vllm_config, "use_v2_model_runner", True) is False
        or gr.attention_backend is not GRAttentionBackend.CUSTOM
    ):
        raise ValueError("Hybrid Beam requires CUDA V2 with CUSTOM attention")
    model_config = vllm_config.model_config
    if not model_config.enforce_eager or str(model_config.dtype) != "torch.bfloat16":
        raise ValueError("CUDA hybrid Beam requires enforce_eager=True and BF16")
    cache_config = vllm_config.cache_config
    if any(
        getattr(cache_config, name, "auto") not in ("auto", "bfloat16")
        for name in ("cache_dtype", "mamba_cache_dtype")
    ):
        raise ValueError("CUDA hybrid Beam requires BF16 attention and convolution caches")
    if cache_config.mamba_ssm_cache_dtype != "float32" or getattr(
        cache_config, "use_replayssm", False
    ):
        raise ValueError("CUDA hybrid Beam requires FP32 SSM state without ReplaySSM")
    if (
        gr.beam_graph_enabled
        or gr.deployment.prefill_graph_enabled
        or gr.deployment.dense_prefill != "off"
    ):
        raise ValueError("CUDA hybrid Beam does not support graphs or dense prefill")


class CudaGRPlatform(GRPlatform, CudaPlatform):
    native_platform_type = CudaPlatformBase
    backend_id = "cuda"
    beam_attention_backend_cls = (
        "vllm_gr.v1.attention.backends.cuda.beam_attn.CudaBeamAttentionBackend"
    )
    canonical_constraint_backend = cuda_family.CANONICAL_CONSTRAINT_BACKEND
    supports_online_trie_reload = True
    default_worker_decision = cuda_family.DEFAULT_WORKER_DECISION
    supports_unconstrained = cuda_family.SUPPORTS_UNCONSTRAINED
    supports_dynamic_width = cuda_family.SUPPORTS_DYNAMIC_WIDTH
    supports_short_suffix_attention = True

    def get_gr_worker_cls(self) -> str:
        return cuda_family.WORKER_CLS

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        cuda_family.check_and_update_gr_config(config, "CUDA")

    def get_hybrid_beam_execution_mode(
        self, vllm_config: VllmConfig, model_spec: BeamModelSpec
    ) -> BeamExecutionMode | None:
        from vllm_gr.models.qwen3_5 import QWEN3_5_0_8B

        if model_spec.variant != QWEN3_5_0_8B:
            return None
        validate_cuda_hybrid_beam_config(vllm_config)
        return "prefill_only"

    def check_environment(self) -> dict[str, str]:
        from ..compat import check_vllm_runtime

        if cuda_platform_plugin() is None:
            raise RuntimeError("CUDA integration requires the native CUDA platform")

        report = check_vllm_runtime()
        report["platform"] = "cuda"
        return report
