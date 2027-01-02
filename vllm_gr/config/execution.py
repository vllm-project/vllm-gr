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
    from vllm_gr.v1.beam.admission import BeamLimits


def require_beam_config(config: object) -> GRConfig:
    gr_config = GRConfig.from_vllm_config(config)
    if gr_config.beam_max_width is None:
        raise ValueError("Beam search requires gr.beam_width configured at engine startup")
    return gr_config


def validate_gr_execution_config(config: Any, *, limits: BeamLimits | None = None) -> None:
    """Reject unsupported Asynchronous scheduling runtimes before native/Worker request allocation."""
    require_beam_config(config)
    validate_gr_execution_runtime(config, limits=limits)


def validate_user_kv_startup(config: VllmConfig, platform: GRPlatform) -> None:
    """Check static User KV requirements before native Worker startup."""
    # A vendor subclass could otherwise inherit a built-in policy and bypass its own checks.
    if hasattr(type(platform), "get_user_kv_graph_policy"):
        raise ValueError(
            "Replace get_user_kv_graph_policy with get_user_kv_admission_policy for User KV"
        )
    if getattr(getattr(config, "model_config", None), "is_hybrid", False):
        platform.validate_hybrid_user_kv_startup(config)
    else:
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


def _validate_hybrid_config(config: Any, limits: BeamLimits) -> None:
    """Check the hybrid Beam contract selected by the platform."""
    gr = require_beam_config(config)
    if limits.execution_mode == "prefill_only" and gr.beam_max_decode_steps != 1:
        raise ValueError("Prefill-only Beam requires max_decode_steps=1")
    if limits.execution_mode == "hybrid_decode" and not 2 <= gr.beam_max_decode_steps <= 8:
        raise ValueError("Hybrid Beam Decode requires max_decode_steps between 2 and 8")
    if (
        limits.gdn_state_owner == "native"
        and config.scheduler_config.disable_hybrid_kv_cache_manager is not False
    ):
        raise ValueError("Hybrid Beam requires the hybrid KV cache manager")
    if gr.beam_sid_stage_vocab:
        raise ValueError("Hybrid Beam does not support sid_stage_vocab")
    deployment = gr.deployment
    mode = configured_constraint_mode(gr)
    if mode is ConstraintMode.TABLE:
        if gr.beam_max_decode_steps != CONSTRAINT_TABLE_MAX_DECODE_STEPS:
            raise ValueError("Hybrid Beam constraint tables require max_decode_steps=3")
    elif limits.gdn_state_owner == "session" and mode in (None, ConstraintMode.NONE):
        if limits.requires_fixed_prefill_widths and gr.beam_candidate_width not in (
            None,
            gr.beam_max_width,
        ):
            raise ValueError("Prefill requires beam_candidate_width to equal beam_max_width")
    elif mode is not ConstraintMode.NONE:
        raise ValueError("Hybrid Beam requires constraint_mode='none' or 'table'")
    if deployment.beam_width is None and limits.gdn_state_owner == "native":
        raise ValueError("Hybrid Beam requires gr.beam_width and gr.candidate_width")
    if deployment.prefix_policy != "off":
        raise ValueError("Hybrid Beam does not support prefix caching with prefix_policy")
    if gr.user_kv.enabled:
        # Managed histories live in native cache blocks and need their recurrent states.
        if not config.cache_config.enable_prefix_caching:
            raise ValueError("Hybrid Beam User KV requires enable_prefix_caching=True")
    elif config.cache_config.enable_prefix_caching:
        raise ValueError("Hybrid Beam supports prefix caching only with gr.user_kv.enabled=True")


def validate_gr_execution_runtime(config: Any, *, limits: BeamLimits | None = None) -> None:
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
    if is_hybrid and limits is None:
        from vllm_gr.v1.beam.admission import beam_limits

        limits = beam_limits(config)
    hybrid_mode = limits is not None and limits.execution_mode in ("prefill_only", "hybrid_decode")
    if (
        is_hybrid
        and limits is not None
        and hybrid_mode
        and not getattr(model, "is_encoder_decoder", False)
    ):
        _validate_hybrid_config(config, limits)
    elif (
        is_hybrid
        or hybrid_mode
        or getattr(model, "is_encoder_decoder", False)
        or getattr(model, "is_multimodal_model", False)
    ):
        raise ValueError("Asynchronous scheduling requires a uniform text decoder model")
    dtype = getattr(model, "dtype", None)
    if dtype is not None and str(dtype) not in ("torch.float16", "torch.bfloat16"):
        raise ValueError("Asynchronous scheduling requires FP16 or BF16")
    if getattr(model, "quantization", None) is not None:
        raise ValueError("Asynchronous scheduling does not support quantization")
