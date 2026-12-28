# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam startup requirements shared by frontends and workers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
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


def _validate_hybrid_config(config: Any, execution_mode: BeamExecutionMode) -> None:
    """Check the hybrid Beam contract selected by the platform."""
    gr = require_beam_config(config)
    if config.scheduler_config.disable_hybrid_kv_cache_manager is not False:
        raise ValueError("Hybrid Beam requires the hybrid KV cache manager")
    if execution_mode == "prefill_only" and gr.beam_max_decode_steps != 1:
        raise ValueError("Prefill-only Beam requires max_decode_steps=1")
    if execution_mode == "hybrid_decode" and not 2 <= gr.beam_max_decode_steps <= 8:
        raise ValueError("Hybrid Beam Decode requires max_decode_steps between 2 and 8")
    if gr.beam_sid_stage_vocab:
        raise ValueError("Hybrid Beam does not support sid_stage_vocab")
    deployment = gr.deployment
    mode = configured_constraint_mode(gr)
    if mode is ConstraintMode.TABLE:
        if gr.beam_max_decode_steps != CONSTRAINT_TABLE_MAX_DECODE_STEPS:
            raise ValueError("Hybrid Beam constraint tables require max_decode_steps=3")
        widths = (gr.beam_max_width,) * CONSTRAINT_TABLE_MAX_DECODE_STEPS
    elif mode is ConstraintMode.NONE:
        widths = (gr.beam_max_width,)
    else:
        raise ValueError("Hybrid Beam requires constraint_mode='none' or 'table'")
    if (
        deployment.beam_batch_sizes != (1,)
        or deployment.beam_width != widths
        or deployment.candidate_width != deployment.beam_width
    ):
        raise ValueError(
            "Hybrid Beam requires beam_batch_sizes=[1] and fixed candidate_width=beam_width "
            "with three entries for a constraint table or one for unconstrained search"
        )
    if (
        config.cache_config.enable_prefix_caching
        or deployment.prefix_policy != "off"
        or gr.user_kv.enabled
    ):
        raise ValueError("Hybrid Beam does not support prefix caching or User KV")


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
        and execution_mode in ("prefill_only", "hybrid_decode")
        and not getattr(model, "is_encoder_decoder", False)
    ):
        _validate_hybrid_config(config, execution_mode)
    elif (
        is_hybrid
        or execution_mode in ("prefill_only", "hybrid_decode")
        or getattr(model, "is_encoder_decoder", False)
        or getattr(model, "is_multimodal_model", False)
    ):
        raise ValueError("Asynchronous scheduling requires a uniform text decoder model")
    dtype = getattr(model, "dtype", None)
    if dtype is not None and str(dtype) not in ("torch.float16", "torch.bfloat16"):
        raise ValueError("Asynchronous scheduling requires FP16 or BF16")
    if getattr(model, "quantization", None) is not None:
        raise ValueError("Asynchronous scheduling does not support quantization")
