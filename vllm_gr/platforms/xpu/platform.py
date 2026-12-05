# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Intel XPU platform for fixed-width, eager, persistent Beam execution."""

from __future__ import annotations

from typing import Any

from vllm.platforms.xpu import XPUPlatform

from vllm_gr.config import GRConfig
from vllm_gr.platforms.interface import GRPlatform


class XPUGRPlatform(GRPlatform, XPUPlatform):
    native_platform_type = XPUPlatform
    backend_id = "xpu"
    default_use_v2_model_runner = True
    default_worker_decision = True
    supports_unconstrained = True

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.v1.worker.xpu.worker.XPUGRWorker"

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
        if config.cache_config.cache_dtype not in ("auto", "bfloat16", "float16"):
            raise ValueError("XPU Beam requires unquantized KV cache")
        from vllm_gr.config.execution import validate_gr_execution_runtime

        validate_gr_execution_runtime(config)
        if not config.use_v2_model_runner:
            raise ValueError("XPU Beam requires VLLM_USE_V2_MODEL_RUNNER=1")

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

    @classmethod
    def get_gr_attention_backend_cls(
        cls, selected_backend: Any, attn_selector_config: Any, num_heads: int | None = None
    ) -> str:
        return "vllm_gr.v1.attention.backends.beam_attn_xpu.XPUBeamAttentionBackend"

    def get_attention_execution(self):
        from vllm_gr.v1.attention.backends import beam_attn_xpu

        return beam_attn_xpu
