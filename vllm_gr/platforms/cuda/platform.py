# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA platform extensions for GR."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.platforms.cuda import CudaPlatform, CudaPlatformBase

from .. import cuda_family, cuda_platform_plugin
from ..interface import BeamDecodeMetadataBuilder, GRPlatform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.config import GRConfig
    from vllm_gr.v1.beam.attention_context import BeamAttentionContext


class CudaGRPlatform(GRPlatform, CudaPlatform):
    native_platform_type = CudaPlatformBase
    backend_id = "cuda"
    beam_attention_backend_cls = (
        "vllm_gr.v1.attention.backends.cuda.beam_attn.CudaBeamAttentionBackend"
    )
    canonical_constraint_backend = cuda_family.CANONICAL_CONSTRAINT_BACKEND
    default_worker_decision = cuda_family.DEFAULT_WORKER_DECISION
    supports_unconstrained = cuda_family.SUPPORTS_UNCONSTRAINED
    supports_dynamic_width = cuda_family.SUPPORTS_DYNAMIC_WIDTH
    supports_short_suffix_attention = True

    def get_gr_worker_cls(self) -> str:
        return cuda_family.WORKER_CLS

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        cuda_family.check_and_update_gr_config(config, "CUDA")

    def check_environment(self) -> dict[str, str]:
        from ..compat import check_vllm_runtime

        if cuda_platform_plugin() is None:
            raise RuntimeError("CUDA integration requires the native CUDA platform")

        report = check_vllm_runtime()
        report["platform"] = "cuda"
        return report

    def create_beam_context(
        self, runner: Any, gr_cfg: GRConfig, *, max_batch: int = 1
    ) -> BeamAttentionContext:
        from vllm_gr.v1.attention.backends.cuda.context import create_beam_context

        return create_beam_context(runner, gr_cfg, max_batch=max_batch)

    def get_beam_decode_metadata_builder(self, runner: Any) -> BeamDecodeMetadataBuilder:
        return cuda_family.get_beam_decode_metadata_builder(runner)
