# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

from vllm_musa.platform import MUSAPlatform as NativeMUSAPlatform

from vllm_gr.config import GRConfig
from vllm_gr.config.models import runtime_constraint_table

from ..compat import check_vllm_runtime
from ..interface import GRPlatform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.v1.beam.admission import BeamLimits
    from vllm_gr.v1.beam.attention_context import BeamAttentionContext

    from ..interface import BeamDecodeMetadataBuilder


class MUSAPlatform(GRPlatform, NativeMUSAPlatform):
    backend_id = "musa"
    native_platform_type = NativeMUSAPlatform
    default_worker_decision = True
    supports_beam_decode_graph = False
    supports_beam_prefill_graph = False

    def get_beam_limits(self, config: VllmConfig) -> BeamLimits:
        return replace(
            super().get_beam_limits(config), constraint_backend=None, runner_generation="v2"
        )

    def check_and_update_gr_config(self, vllm_config: VllmConfig) -> None:
        config = GRConfig.from_vllm_config(vllm_config)
        if runtime_constraint_table(config) is not None:
            raise ValueError("MUSA does not support a GR constraint table in this release")
        deployment = replace(
            config.deployment,
            prefill_graph_enabled=(
                config.deployment.prefill_graph_enabled and self.supports_beam_prefill_graph
            ),
        )
        replace(
            config,
            beam_graph_enabled=config.beam_graph_enabled and self.supports_beam_decode_graph,
            deployment=deployment,
        ).write_to_vllm_config(vllm_config)

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.v1.worker.musa.worker.MUSAGRWorker"

    def check_environment(self) -> dict[str, str]:
        return check_vllm_runtime()

    supports_unconstrained = True

    beam_attention_backend_cls = (
        "vllm_gr.v1.attention.backends.musa.beam_attn.MUSABeamAttentionBackend"
    )

    def create_beam_context(
        self, runner: Any, gr_cfg: GRConfig, *, max_batch: int = 1
    ) -> BeamAttentionContext:
        from vllm_gr.v1.beam.attention_context import BeamAttentionContext
        from vllm_gr.v1.worker.gr_context import _create_beam_context

        return _create_beam_context(
            runner, gr_cfg, max_batch=max_batch, context_cls=BeamAttentionContext
        )

    def get_beam_decode_metadata_builder(self, runner: Any) -> BeamDecodeMetadataBuilder:
        from vllm_gr.v1.attention.backends.beam_attn_metadata import (
            BeamAttentionMetadata,
        )
        from vllm_gr.v1.attention.backends.beam_attn_metadata_async import (
            build_async_metadata,
        )

        return partial(
            build_async_metadata,
            metadata_cls=BeamAttentionMetadata,
            prefix_rows_are_identity=True,
        )
