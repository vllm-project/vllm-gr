# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Intel XPU platform for fixed-width, eager, persistent Beam execution."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from vllm.platforms.xpu import XPUPlatform
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.platforms.interface import GRPlatform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.v1.beam.admission import BeamLimits


class XPUGRPlatform(GRPlatform, XPUPlatform):
    native_platform_type = XPUPlatform
    backend_id = "xpu"
    default_worker_decision = True
    supports_unconstrained = True
    beam_attention_backend_cls = (
        "vllm_gr.v1.attention.backends.beam_attn_xpu.XPUBeamAttentionBackend"
    )

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.v1.worker.xpu.worker.XPUGRWorker"

    def get_beam_limits(self, config: VllmConfig) -> BeamLimits:
        return replace(super().get_beam_limits(config), runner_generation="v2")

    def check_and_update_gr_config(self, config: Any) -> None:
        gr = GRConfig.from_vllm_config(config)
        if gr.beam_max_width is None:
            return
        if (
            not config.model_config.enforce_eager
            or gr.beam_graph_enabled
            or gr.deployment.prefill_graph_enabled
        ):
            raise ValueError("XPU Beam requires eager execution with both GR graph modes disabled")
        if gr.attention_backend is None or gr.attention_backend.value != "CUSTOM":
            raise ValueError("XPU Beam requires attention_backend='CUSTOM'")
        if gr.constraint is not None and gr.constraint.mode.value != "none":
            raise ValueError("XPU Beam does not yet support canonical constraint tables")
        if gr.beam_worker_decision is not True:
            raise ValueError("XPU Beam requires gr.worker_decision=True")
        for widths in (gr.deployment.beam_width, gr.deployment.candidate_width):
            if widths is not None and len(set(widths)) != 1:
                raise ValueError("XPU Beam currently requires fixed width schedules")
        candidate_width = resolve_candidate_width(gr)
        if candidate_width < gr.beam_max_width:
            raise ValueError(
                f"XPU Beam beam_candidate_width={candidate_width} must be at least "
                f"beam_max_width={gr.beam_max_width} for single-row Prefill"
            )
        cache_dtype = config.cache_config.cache_dtype
        if cache_dtype not in ("auto", "bfloat16", "float16"):
            raise ValueError("XPU Beam requires unquantized KV cache")
        if (
            cache_dtype != "auto"
            and STR_DTYPE_TO_TORCH_DTYPE[cache_dtype] != config.model_config.dtype
        ):
            raise ValueError(
                f"XPU Beam KV cache dtype {cache_dtype!r} must match model dtype "
                f"{config.model_config.dtype}; use kv_cache_dtype='auto' to inherit it"
            )
        from vllm_gr.config.execution import validate_gr_execution_runtime

        validate_gr_execution_runtime(config)

    def validate_gr_request(self, config: Any, request: Any) -> None:
        self.check_and_update_gr_config(config)
        if request is None:
            return
        if len(request.items) != 1:
            raise ValueError("XPU Beam currently supports one prompt per session")
        params = request.beam_params
        if params.dynamic_beam_widths is not None or params.per_parent_beam_widths is not None:
            raise ValueError("XPU Beam currently requires a fixed Beam width")

    def check_environment(self) -> dict[str, str]:
        import torch

        from vllm_gr.platforms import xpu_platform_plugin
        from vllm_gr.platforms.compat import check_vllm_runtime

        if xpu_platform_plugin() is None or not torch.xpu.is_available():
            raise RuntimeError("XPU integration requires an available native Intel XPU runtime")
        report = check_vllm_runtime()
        report.update(torch=torch.__version__, platform="xpu")
        return report
