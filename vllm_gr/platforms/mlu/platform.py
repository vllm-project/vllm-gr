# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""GR platform integration for the pinned Cambricon ModelRunner V2 stack."""

from __future__ import annotations

import math
import struct
from dataclasses import replace
from importlib import import_module
from typing import TYPE_CHECKING

from vllm_mlu.platforms.mlu import MLUPlatform

from vllm_gr.config import (
    CONSTRAINT_TABLE_FORMAT,
    MULTI_TRIE_CONSTRAINT_TABLE_FORMAT,
    ConstraintBackendKind,
    ConstraintMode,
    GRAttentionBackend,
)
from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    GRConfig,
    SUPPORTED_BEAM_BATCH_SIZES,
    configured_constraint_mode,
    resolve_candidate_width,
    runtime_constraint_table,
)
from vllm_gr.platforms.admission import local_kv_geometry
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.interface import GRPlatform, _building_gr_attention_engine

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    from vllm_gr.platforms.admission import BeamLimits
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest

_WIDE_BEAM_WIDTHS = (32, 128)
_PAGED_BEAM_WIDTHS = (4, *_WIDE_BEAM_WIDTHS)
_SUPPORTED_BEAM_WIDTHS = (1, *_PAGED_BEAM_WIDTHS)
_GRAPH_BEAM_WIDTH = 4
_GRAPH_MAX_MODEL_LEN = 256
_WIDE_GRAPH_MAX_MODEL_LEN = 1024


class MLUGRPlatform(GRPlatform, MLUPlatform):
    """Keep the native platform ABI and select the GR MLU Worker."""

    backend_id = "mlu"
    native_platform_type = MLUPlatform
    vendor_distribution = "vllm-mlu"
    beam_attention_backend_cls = (
        "vllm_gr.v1.attention.backends.beam_attn_mlu.MLUBeamAttentionBackend"
    )
    default_worker_decision = True
    supports_unconstrained = True
    supports_dynamic_width = True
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
            width not in _PAGED_BEAM_WIDTHS or config.model_config.hf_config.model_type != "qwen3"
        ):
            supported = ", ".join(map(str, _PAGED_BEAM_WIDTHS))
            raise ValueError(
                f"gr.mlu_paged_decode requires a Qwen3 Beam profile with W in {supported}"
            )
        table = runtime_constraint_table(gr)
        if (
            width is None
            and gr.attention_backend is not GRAttentionBackend.CUSTOM
            and table is None
            and not deployment.mlu_streaming_head
        ):
            return
        if width is None or width not in _SUPPORTED_BEAM_WIDTHS:
            raise ValueError(f"MLU GR requires a fixed Beam width in {_SUPPORTED_BEAM_WIDTHS}")
        unconstrained = configured_constraint_mode(gr) is ConstraintMode.NONE
        if not unconstrained:
            candidate_width = resolve_candidate_width(gr)
            if (
                table is None
                or not table.enabled
                or table.backend is not ConstraintBackendKind.PLATFORM
                or table.format not in (CONSTRAINT_TABLE_FORMAT, MULTI_TRIE_CONSTRAINT_TABLE_FORMAT)
                or table.max_top_k is None
                or table.max_top_k < candidate_width
            ):
                raise ValueError(
                    "MLU GR requires an enabled canonical platform table with "
                    f"max_top_k >= {candidate_width}"
                )
        batch_sizes = deployment.beam_batch_sizes
        if any(size not in SUPPORTED_BEAM_BATCH_SIZES for size in batch_sizes):
            raise ValueError(f"MLU GR supports Beam batch sizes in {SUPPORTED_BEAM_BATCH_SIZES}")
        max_batch_size = max(batch_sizes)
        if max_batch_size > 1 and not deployment.mlu_paged_decode:
            raise ValueError("MLU GR B>1 requires gr.mlu_paged_decode: true")
        parallel = getattr(config, "parallel_config", None)
        tp = getattr(parallel, "tensor_parallel_size", 1)
        quantization = getattr(config.model_config, "quantization", None)
        if deployment.mlu_streaming_head and (
            unconstrained
            or width not in _WIDE_BEAM_WIDTHS
            or tp != 1
            or quantization is not None
            or config.model_config.hf_config.model_type != "qwen3"
        ):
            raise ValueError(
                "gr.mlu_streaming_head requires an unquantized Qwen3 Catalog Beam "
                "profile with TP=1 and W=32 or W=128"
            )
        if (tp > 1 or quantization is not None) and (
            tp not in (1, 2)
            or (tp > 1 and quantization is not None)
            or quantization not in (None, "awq_mlu")
            or config.model_config.hf_config.model_type != "qwen3"
            or max_batch_size > 1
            or gr.beam_graph_enabled
        ):
            raise ValueError(
                "MLU GR TP=2 and AWQ each require a single-request eager Qwen3 profile"
            )
        if not 1 <= gr.beam_max_decode_steps <= CONSTRAINT_TABLE_MAX_DECODE_STEPS or (
            not unconstrained and gr.beam_max_decode_steps != CONSTRAINT_TABLE_MAX_DECODE_STEPS
        ):
            raise ValueError(
                "MLU GR supports up to three stages and requires three for Catalog Beam"
            )
        if gr.beam_worker_decision is not True:
            raise ValueError("MLU GR requires Worker Beam decisions")
        result_width = deployment.result_width
        if result_width is not None and (
            not isinstance(result_width, int) or not 1 <= result_width <= width
        ):
            raise ValueError(f"MLU GR requires a static result_width between 1 and {width}")
        if gr.attention_backend is not GRAttentionBackend.CUSTOM:
            raise ValueError("MLU GR requires CUSTOM Beam attention")
        if deployment.prefill_graph_enabled and not gr.beam_graph_enabled:
            raise ValueError("MLU GR Prefill graphs require GR Decode graphs")
        graph_attention = deployment.mlu_paged_decode or (
            width == _GRAPH_BEAM_WIDTH and max_batch_size == 1
        )
        graph_max_model_len = (
            _WIDE_GRAPH_MAX_MODEL_LEN
            if width in _WIDE_BEAM_WIDTHS and deployment.mlu_paged_decode
            else _GRAPH_MAX_MODEL_LEN
        )
        if gr.beam_graph_enabled and (
            not graph_attention
            or config.model_config.max_model_len > graph_max_model_len
            or config.model_config.hf_config.model_type != "qwen3"
        ):
            raise ValueError(
                f"MLU GR graphs require paged Decode or W={_GRAPH_BEAM_WIDTH}, B=1 "
                "on a Qwen3 profile "
                f"and max-model-len <= {graph_max_model_len}"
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
        decode_rows = max_batch_size * width
        if config.scheduler_config.max_num_batched_tokens < decode_rows:
            raise ValueError(
                f"MLU GR requires a token budget for {decode_rows} physical Decode rows"
            )
        if max_batch_size > 1 and config.scheduler_config.max_num_seqs < max_batch_size:
            raise ValueError(f"MLU GR requires max_num_seqs >= {max_batch_size}")
        from vllm_gr.v1.core.sched.mlu_scheduler import configure_gr_scheduler

        configure_gr_scheduler(config)

    def get_beam_limits(self, config: VllmConfig) -> BeamLimits:
        limits = super().get_beam_limits(config)
        gr = GRConfig.from_vllm_config(config)
        width = gr.beam_max_width
        if width is None:
            return limits
        kv_heads, head_size = local_kv_geometry(config)
        return replace(
            limits,
            max_decode_rows=max(gr.deployment.beam_batch_sizes) * width,
            retain_candidate_widths=True,
            local_kv_heads=kv_heads,
            head_size=head_size,
        )

    def validate_gr_request(self, config: VllmConfig, request: BeamBatchRequest | None) -> None:
        if request is None:
            return
        gr = GRConfig.from_vllm_config(config)
        width = gr.beam_max_width
        params = request.beam_params
        table = runtime_constraint_table(gr)
        unconstrained = configured_constraint_mode(gr) is ConstraintMode.NONE
        batch_sizes = gr.deployment.beam_batch_sizes
        if len(request.items) not in batch_sizes:
            raise GRDeviceRequestError(
                f"MLU GR requires a startup Beam batch size in {batch_sizes}"
            )
        if params.temperature > 0:
            try:
                temperature = struct.unpack("=f", struct.pack("=f", params.temperature))[0]
            except OverflowError:
                temperature = math.inf
            if temperature == 0 or not math.isfinite(temperature):
                raise GRDeviceRequestError(
                    "MLU Beam requires positive temperature to be finite and nonzero in float32"
                )
        if (
            width is None
            or width not in _SUPPORTED_BEAM_WIDTHS
            or params.beam_width != width
            or not 1 <= params.max_tokens <= gr.beam_max_decode_steps
            or (not unconstrained and params.max_tokens != CONSTRAINT_TABLE_MAX_DECODE_STEPS)
            or not 1 <= request.output_options.num_return_sequences <= width
        ):
            raise GRDeviceRequestError(f"MLU GR request exceeds its Beam deployment with W={width}")
        if table is not None and table.max_top_k is not None:
            top_k = params.candidate_width or width
            if params.per_parent_beam_widths is not None:
                output_widths = params.dynamic_beam_widths or (width,) * params.max_tokens
                top_k = max(
                    min(k, w)
                    for k, w in zip(params.per_parent_beam_widths, output_widths, strict=True)
                )
            if top_k > table.max_top_k:
                raise GRDeviceRequestError("MLU Beam request exceeds Catalog max_top_k")
        if any(item.trie_id != 0 for item in request.items) and (
            table is None or table.format != MULTI_TRIE_CONSTRAINT_TABLE_FORMAT
        ):
            raise GRDeviceRequestError("MLU GR single-Trie tables require trie_id=0")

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
