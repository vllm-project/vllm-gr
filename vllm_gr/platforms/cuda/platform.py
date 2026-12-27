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


def _supports_hybrid_beam(model_spec: BeamModelSpec) -> bool:
    """Check the shared Beam pool and the native GDN prefill kernel requirements."""
    from vllm_gr.models.beam_model_spec import FullAttentionLayerSpec, GDNLayerSpec
    from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionBackend

    # All Beam pools use one model-wide attention geometry. GDN layers use
    # native state slots and may have a different number of key and value heads.
    full_attention_shapes = set()
    has_gdn = False
    for layer in model_spec.layers:
        if isinstance(layer, FullAttentionLayerSpec):
            if (
                layer.total_num_attention_heads % layer.total_num_kv_heads
                or not CudaBeamAttentionBackend.supports_head_size(layer.head_size)
                or layer.head_size & (layer.head_size - 1)
            ):
                return False
            full_attention_shapes.add(
                (layer.total_num_attention_heads, layer.total_num_kv_heads, layer.head_size)
            )
        elif isinstance(layer, GDNLayerSpec):
            # Native causal_conv1d_fn accepts widths 2..7 and the FLA
            # chunk_delta_h fallback supports key head dimensions up to 256.
            if (
                layer.num_v_heads % layer.num_k_heads
                or not 2 <= layer.conv_kernel_size <= 7
                or layer.head_k_dim > 256
            ):
                return False
            has_gdn = True
        else:
            return False
    return has_gdn and len(full_attention_shapes) == 1


def validate_cuda_hybrid_beam_config(vllm_config: VllmConfig) -> None:
    from vllm_gr.config import GRAttentionBackend, GRConfig

    gr = GRConfig.from_vllm_config(vllm_config)
    if (
        vllm_config.device_config.device_type != "cuda"
        or getattr(vllm_config, "use_v2_model_runner", True) is False
        or gr.attention_backend is not GRAttentionBackend.CUSTOM
    ):
        raise ValueError("Hybrid Beam requires CUDA V2 with CUSTOM attention")
    if gr.beam_worker_decision is not True:
        raise ValueError("CUDA hybrid Beam requires worker_decision=True")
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
        if not _supports_hybrid_beam(model_spec):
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
