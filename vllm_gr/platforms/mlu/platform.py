# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""GR platform integration for the pinned Cambricon ModelRunner V2 stack."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from typing import TYPE_CHECKING

from vllm_mlu.platforms.mlu import MLUPlatform

from vllm_gr.config import CONSTRAINT_TABLE_FORMAT, ConstraintBackendKind, GRAttentionBackend
from vllm_gr.config.models import GRConfig, runtime_constraint_table
from vllm_gr.platforms.admission import local_kv_geometry
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.interface import GRPlatform, _building_gr_attention_engine

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    from vllm_gr.platforms.admission import BeamLimits
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest

_WIDTHS = (1, 4, 32, 128)
_STEPS = 3
_GRAPH_MAX_MODEL_LEN = 256


class MLUGRPlatform(GRPlatform, MLUPlatform):
    """Keep the native platform ABI and select the GR MLU Worker."""

    backend_id = "mlu"
    native_platform_type = MLUPlatform
    vendor_distribution = "vllm-mlu"
    beam_attention_backend_cls = "vllm_gr.v1.attention.backends.beam_attn_mlu.MLUBeamAttentionBackend"
    default_worker_decision = True
    enable_sliced_logits_patch = False

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.v1.worker.mlu.worker.MLUGRWorker"

    def check_environment(self) -> dict[str, str]:
        from vllm_gr.platforms.compat import check_mlu_runtime

        return check_mlu_runtime()

    def prepare_gr_engine(self) -> int:
        # The vendor hooks replace the native EngineCore entry point. Let
        # them register before the GR wrapper captures its delegate, even if
        # the GR general plugin or GRLLM initializes first in this process.
        import_module("vllm_mlu.mlu_hijack")
        from .config_patch import apply_mlu_config_patch

        return apply_mlu_config_patch()

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        gr = GRConfig.from_vllm_config(config)
        width = gr.beam_max_width
        deployment = gr.deployment
        if deployment.mlu_paged_decode and (
            width != 4 or config.model_config.hf_config.model_type != "qwen3"
        ):
            raise ValueError("gr.mlu_paged_decode requires a Qwen3 Beam profile with W=K=4")
        table = runtime_constraint_table(gr)
        if (
            width is None
            and gr.attention_backend is not GRAttentionBackend.CUSTOM
            and table is None
        ):
            return
        if width is None or width not in _WIDTHS:
            raise ValueError(f"MLU GR requires a fixed Beam width in {_WIDTHS}")
        if (
            table is None
            or not table.enabled
            or table.backend is not ConstraintBackendKind.PLATFORM
            or table.format != CONSTRAINT_TABLE_FORMAT
            or table.max_top_k != width
        ):
            raise ValueError(
                f"MLU GR requires an enabled single-Trie platform table with max_top_k={width}"
            )
        widths = (width,) * _STEPS
        if (
            deployment.beam_batch_sizes != (1,)
            or deployment.beam_width != widths
            or deployment.candidate_width != widths
            or gr.beam_max_decode_steps != _STEPS
            or gr.beam_worker_decision is not True
        ):
            raise ValueError(f"MLU GR requires B=1 and three stages with W=K={width}")
        result_width = deployment.result_width
        if result_width is not None and (
            not isinstance(result_width, int) or not 1 <= result_width <= width
        ):
            raise ValueError(f"MLU GR requires a static result_width between 1 and {width}")
        if gr.attention_backend is not GRAttentionBackend.CUSTOM:
            raise ValueError("MLU GR requires CUSTOM Beam attention")
        if deployment.prefill_graph_enabled and not gr.beam_graph_enabled:
            raise ValueError("MLU GR Prefill graphs require GR Decode graphs")
        if gr.beam_graph_enabled and (
            width != 4
            or config.model_config.max_model_len > _GRAPH_MAX_MODEL_LEN
            or config.model_config.hf_config.model_type != "qwen3"
        ):
            raise ValueError(
                "MLU GR graphs require a Qwen3 profile with W=K=4 and max-model-len <= 256"
            )
        if (
            not config.use_v2_model_runner
            or not config.model_config.enforce_eager
            or str(config.model_config.dtype) != "torch.bfloat16"
            or gr.beam_sid_stage_vocab
            or deployment.head_slice != 0
            or config.cache_config.cache_dtype not in ("auto", "bfloat16")
        ):
            raise ValueError(
                "MLU GR requires BF16 ModelRunner V2 with native eager mode and the full logits head"
            )
        if config.scheduler_config.max_num_batched_tokens < width:
            raise ValueError(f"MLU GR requires a token budget for {width} physical Decode rows")
        from vllm_gr.v1.core.sched.mlu_scheduler import configure_gr_scheduler

        configure_gr_scheduler(config)

    def get_beam_limits(self, config: VllmConfig) -> BeamLimits:
        limits = super().get_beam_limits(config)
        width = GRConfig.from_vllm_config(config).beam_max_width
        if width is None:
            return limits
        kv_heads, head_size = local_kv_geometry(config)
        return replace(
            limits,
            max_decode_rows=width,
            retain_candidate_widths=True,
            local_kv_heads=kv_heads,
            head_size=head_size,
        )

    def validate_gr_request(self, config: VllmConfig, request: BeamBatchRequest | None) -> None:
        if request is None:
            return
        width = GRConfig.from_vllm_config(config).beam_max_width
        params = request.beam_params
        if (
            width is None
            or width not in _WIDTHS
            or len(request.items) != 1
            or request.items[0].trie_id != 0
            or params.beam_width != width
            or params.candidate_width not in (None, width)
            or params.dynamic_beam_widths is not None
            or params.per_parent_beam_widths is not None
            or params.max_tokens != _STEPS
            or not 1 <= request.output_options.num_return_sequences <= width
        ):
            raise GRDeviceRequestError(
                f"MLU GR requires one prompt, Trie 0 and three stages with startup W=K={width}"
            )

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        from vllm_gr.constraints.mlu_backend import MLUConstraintBackend

        if str(dtype) != "torch.bfloat16":
            raise ValueError("MLU GR constraint selection requires BF16 model logits")
        return MLUConstraintBackend(table, device=device, max_rows=max_rows, max_top_k=max_top_k)

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum | None,
        attn_selector_config: AttentionSelectorConfig,
        num_heads: int | None = None,
    ) -> str:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if selected_backend is AttentionBackendEnum.CUSTOM and _building_gr_attention_engine():
            if getattr(attn_selector_config, "use_batch_invariant", False):
                raise ValueError("MLU GR Beam attention requires standard TMO attention mode")
        return super().get_attn_backend_cls(
            selected_backend, attn_selector_config=attn_selector_config, num_heads=num_heads
        )
