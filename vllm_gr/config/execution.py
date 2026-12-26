# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam startup requirements shared by frontends and workers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm_gr.config.models import (
    ConstraintMode,
    GRAttentionBackend,
    GRConfig,
    configured_constraint_mode,
)
from vllm_gr.models.qwen3_5 import is_qwen35_hybrid

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.platforms.interface import GRPlatform


def require_beam_config(config: object) -> GRConfig:
    gr_config = GRConfig.from_vllm_config(config)
    if gr_config.beam_max_width is None:
        raise ValueError("Beam search requires gr.beam_width configured at engine startup")
    return gr_config


def validate_gr_execution_config(config: Any) -> None:
    """Reject unsupported Asynchronous scheduling runtimes before native/Worker request allocation."""
    require_beam_config(config)
    validate_gr_execution_runtime(config)


def validate_user_kv_startup(config: VllmConfig, platform: GRPlatform) -> None:
    """Check static User KV requirements before native Worker startup."""
    platform.validate_user_kv_startup(config)
    validate_gr_execution_config(config)


def validate_gr_core_backend(config: Any) -> None:
    """GR startup and session controls require the local Core dispatcher."""
    # Even at DP=1, Ray creates a native EngineCoreActor directly.
    if getattr(getattr(config, "parallel_config", None), "data_parallel_backend", None) == "ray":
        raise ValueError(
            "GR Beam and CUSTOM attention do not support data_parallel_backend='ray'. "
            "Use data_parallel_backend='mp' (--data-parallel-backend mp)."
        )


def _validate_qwen35_prefill(config: Any) -> None:
    from vllm_gr.platforms import get_current_gr_platform

    gr = require_beam_config(config)
    if (
        config.device_config.device_type != "cuda"
        or get_current_gr_platform().backend_id != "cuda"
        or getattr(config, "use_v2_model_runner", True) is False
        or gr.attention_backend is not GRAttentionBackend.CUSTOM
    ):
        raise ValueError("Qwen3.5 prefill requires CUDA V2 with CUSTOM attention")
    model = config.model_config
    if not model.enforce_eager or str(model.dtype) != "torch.bfloat16":
        raise ValueError("Qwen3.5 prefill requires enforce_eager=True and BF16")
    cache = config.cache_config
    if config.scheduler_config.disable_hybrid_kv_cache_manager is not False:
        raise ValueError("Qwen3.5 prefill requires the hybrid KV cache manager")
    if any(
        getattr(cache, name, "auto") not in ("auto", "bfloat16")
        for name in ("cache_dtype", "mamba_cache_dtype")
    ):
        raise ValueError("Qwen3.5 prefill requires BF16 attention and convolution caches")
    if cache.mamba_ssm_cache_dtype != "float32" or getattr(cache, "use_replayssm", False):
        raise ValueError("Qwen3.5 prefill requires FP32 SSM state without ReplaySSM")
    deployment = gr.deployment
    table = configured_constraint_mode(gr) is ConstraintMode.TABLE
    if (
        not 1 <= gr.beam_max_decode_steps <= 8
        or deployment.beam_batch_sizes != (1,)
        or deployment.beam_width != (gr.beam_max_width,) * (3 if table else 1)
        or deployment.candidate_width != deployment.beam_width
    ):
        raise ValueError(
            "Qwen3.5 prefill requires beam_batch_sizes=[1], max_decode_steps in [1, 8], "
            "fixed candidate_width=beam_width with three entries for a constraint table"
        )
    if cache.enable_prefix_caching or deployment.prefix_policy != "off" or gr.user_kv.enabled:
        raise ValueError("Qwen3.5 prefill does not support prefix caching or User KV")
    if (
        gr.beam_graph_enabled
        or deployment.prefill_graph_enabled
        or deployment.dense_prefill != "off"
    ):
        raise ValueError("Qwen3.5 prefill does not support graphs or dense prefill")


def validate_gr_execution_runtime(config: Any) -> None:
    """Validate runtime capabilities after the persistent protocol is admitted."""
    if not config.scheduler_config.async_scheduling:
        raise ValueError("Asynchronous scheduling requires async_scheduling=True")
    if getattr(config.scheduler_config, "enable_chunked_prefill", False):
        raise ValueError("beam_search requires enable_chunked_prefill=False")
    if getattr(config.scheduler_config, "long_prefill_token_threshold", 0):
        raise ValueError("beam_search does not support partial Prefill scheduling")
    parallel = getattr(config, "parallel_config", None)
    for name in (
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ):
        if getattr(parallel, name, 1) != 1:
            raise ValueError("Asynchronous scheduling requires TP/PP/DP/DCP/PCP=1")
    validate_gr_core_backend(config)
    if getattr(parallel, "use_ubatching", False):
        raise ValueError("Asynchronous scheduling does not support microbatching")
    for name in ("speculative_config", "lora_config", "kv_transfer_config", "ec_transfer_config"):
        if getattr(config, name, None) is not None:
            raise ValueError(f"Asynchronous scheduling does not support {name}")
    model = getattr(config, "model_config", None)
    if is_qwen35_hybrid(config):
        _validate_qwen35_prefill(config)
    elif any(
        getattr(model, name, False)
        for name in ("is_encoder_decoder", "is_hybrid", "is_multimodal_model")
    ):
        raise ValueError("Asynchronous scheduling requires a uniform text decoder model")
    dtype = getattr(model, "dtype", None)
    if dtype is not None and str(dtype) not in ("torch.float16", "torch.bfloat16"):
        raise ValueError("Asynchronous scheduling requires FP16 or BF16")
    if getattr(model, "quantization", None) is not None:
        raise ValueError("Asynchronous scheduling does not support quantization")
