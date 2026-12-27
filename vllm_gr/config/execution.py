# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam startup requirements shared by frontends and workers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm_gr.config.models import (
    ConstraintMode,
    GRConfig,
    configured_constraint_mode,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.platforms.interface import GRPlatform
    from vllm_gr.v1.beam.admission import BeamExecutionMode


def require_beam_config(config: object) -> GRConfig:
    gr_config = GRConfig.from_vllm_config(config)
    if gr_config.beam_max_width is None:
        raise ValueError("Beam search requires gr.beam_width configured at engine startup")
    return gr_config


def validate_gr_execution_config(
    config: Any, *, execution_mode: BeamExecutionMode | None = None
) -> None:
    """Reject unsupported Asynchronous scheduling runtimes before native/Worker request allocation."""
    require_beam_config(config)
    validate_gr_execution_runtime(config, execution_mode=execution_mode)


def validate_user_kv_startup(config: VllmConfig, platform: GRPlatform) -> None:
    """Check static User KV requirements before native Worker startup."""
    if getattr(getattr(config, "model_config", None), "is_hybrid", False):
        raise ValueError("Hybrid Beam does not support User KV")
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


def validate_prefill_only_config(config: Any) -> None:
    """Check the portable single-step contract selected by the platform."""
    gr = require_beam_config(config)
    if config.scheduler_config.disable_hybrid_kv_cache_manager is not False:
        raise ValueError("Prefill-only Beam requires the hybrid KV cache manager")
    deployment = gr.deployment
    if (
        gr.beam_max_decode_steps != 1
        or deployment.beam_batch_sizes != (1,)
        or deployment.beam_width != (gr.beam_max_width,)
        or deployment.candidate_width != deployment.beam_width
        or configured_constraint_mode(gr) is not ConstraintMode.NONE
    ):
        raise ValueError(
            "Prefill-only Beam requires beam_batch_sizes=[1], max_decode_steps=1, "
            "fixed candidate_width=beam_width and constraint_mode='none'"
        )
    if (
        config.cache_config.enable_prefix_caching
        or deployment.prefix_policy != "off"
        or gr.user_kv.enabled
    ):
        raise ValueError("Prefill-only Beam does not support prefix caching or User KV")


def validate_gr_execution_runtime(
    config: Any, *, execution_mode: BeamExecutionMode | None = None
) -> None:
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
    is_hybrid = getattr(model, "is_hybrid", False)
    if is_hybrid and execution_mode is None:
        from vllm_gr.v1.beam.admission import beam_limits

        execution_mode = beam_limits(config).execution_mode
    if (
        is_hybrid
        and execution_mode == "prefill_only"
        and not getattr(model, "is_encoder_decoder", False)
    ):
        validate_prefill_only_config(config)
    elif (
        is_hybrid
        or execution_mode == "prefill_only"
        or getattr(model, "is_encoder_decoder", False)
        or getattr(model, "is_multimodal_model", False)
    ):
        raise ValueError("Asynchronous scheduling requires a uniform text decoder model")
    dtype = getattr(model, "dtype", None)
    if dtype is not None and str(dtype) not in ("torch.float16", "torch.bfloat16"):
        raise ValueError("Asynchronous scheduling requires FP16 or BF16")
    if getattr(model, "quantization", None) is not None:
        raise ValueError("Asynchronous scheduling does not support quantization")
