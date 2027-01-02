# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA platform extensions for GR."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.platforms.cuda import CudaPlatform, CudaPlatformBase

from .. import cuda_family, cuda_platform_plugin, get_vendor_platform
from ..interface import GRPlatform

if TYPE_CHECKING:
    from vllm.config import VllmConfig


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

    @classmethod
    def reset_global_graph_pool(cls) -> None:
        # Wrappers imported before the worker installed the GR platform may
        # still capture through the vendor class. vLLM resets the current
        # class at shutdown, which otherwise shadows the old pool on its base.
        super().reset_global_graph_pool()
        vendor = get_vendor_platform()
        if isinstance(vendor, CudaPlatformBase) and not isinstance(vendor, GRPlatform):
            vendor.reset_global_graph_pool()

    def get_gr_worker_cls(self) -> str:
        return cuda_family.WORKER_CLS

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        cuda_family.check_and_update_gr_config(config, "CUDA")

    def install_ranking_attention_hooks(self) -> None:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        from vllm_gr.v1.worker.cuda.v2 import ranking

        GPUModelRunner.execute_model = ranking.make_patched_execute_model(
            GPUModelRunner.execute_model
        )
        GPUModelRunner.add_requests = ranking.make_patched_add_requests(GPUModelRunner.add_requests)
        GPUModelRunner.sample_tokens = ranking.make_patched_sample_tokens(
            GPUModelRunner.sample_tokens
        )
        GPUModelRunner._dummy_sampler_run = ranking.make_patched_dummy_sampler_run(
            GPUModelRunner._dummy_sampler_run
        )

    def check_environment(self) -> dict[str, str]:
        from ..compat import check_vllm_runtime

        if cuda_platform_plugin() is None:
            raise RuntimeError("CUDA integration requires the native CUDA platform")

        report = check_vllm_runtime()
        report["platform"] = "cuda"
        return report
