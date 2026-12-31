# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam startup requirements shared by frontends and workers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from vllm_gr.config.models import GRConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.platforms.interface import GRPlatform


def require_beam_config(config: object) -> GRConfig:
    gr_config = GRConfig.from_vllm_config(config)
    if gr_config.beam_max_width is None:
        raise ValueError("Beam search requires gr.beam_width configured at engine startup")
    return gr_config


# Native vLLM online W8A8 FP8 methods for CUDA-placement platforms. The LM head
# and KV cache stay unquantized.
BEAM_ONLINE_FP8_QUANTIZATIONS = frozenset({"fp8", "fp8_per_channel"})


def validate_beam_quantization_config(quantization: str | None, quantization_config: Any) -> None:
    if quantization_config is None:
        return
    if quantization == "fp8":
        raise ValueError(
            "Beam quantization='fp8' requires quantization_config to be omitted. "
            "Use fp8_per_channel to configure ignore."
        )
    if isinstance(quantization_config, Mapping):
        unsupported = quantization_config.keys() - {"ignore"}
    else:
        from vllm.config.quantization import resolve_quantization_config

        # The serve parser may pass an unexpanded object containing only
        # ``ignore``. Merge it with the shorthand before checking overrides.
        effective = resolve_quantization_config(quantization, quantization_config)
        defaults = resolve_quantization_config(quantization, None)
        unsupported = {
            key
            for key in ("linear", "moe", "targets")
            if getattr(effective, key) != getattr(defaults, key, None)
        }
    if unsupported:
        raise ValueError(
            f"Beam quantization_config only supports ignore, got {sorted(unsupported)}"
        )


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
    if any(
        getattr(model, name, False)
        for name in ("is_encoder_decoder", "is_hybrid", "is_multimodal_model")
    ):
        raise ValueError("Asynchronous scheduling requires a uniform text decoder model")
    dtype = getattr(model, "dtype", None)
    if dtype is not None and str(dtype) not in ("torch.float16", "torch.bfloat16"):
        raise ValueError("Asynchronous scheduling requires FP16 or BF16")
    quantization = getattr(model, "quantization", None)
    if quantization is not None:
        device = getattr(getattr(config, "device_config", None), "device", None)
        device_type = str(device).split(":", 1)[0] if device is not None else None
        if device_type != "cuda" or quantization not in BEAM_ONLINE_FP8_QUANTIZATIONS:
            raise ValueError(
                "Asynchronous scheduling supports only fp8 or fp8_per_channel quantization "
                "on CUDA devices (including supported ROCm platforms), "
                f"got {quantization!r} on {device_type}"
            )
        if getattr(getattr(config, "quant_config", None), "is_checkpoint_fp8_serialized", False):
            raise ValueError("Beam requires an FP16 or BF16 checkpoint for online FP8 quantization")
        validate_beam_quantization_config(quantization, getattr(model, "quantization_config", None))
        _validate_fp8_linear_backend(config, quantization)


def _validate_fp8_linear_backend(config: Any, quantization: str) -> None:
    """Reject FP8 choices that can select a weight-only Marlin kernel."""
    if quantization not in BEAM_ONLINE_FP8_QUANTIZATIONS:
        return

    kernel_config = getattr(config, "kernel_config", None)
    default_backend = getattr(kernel_config, "linear_backend", "auto")
    per_quant = getattr(kernel_config, "linear_backend_per_quant", None) or {}
    fp8_marlin_override = any(
        "fp8" in str(quantization_key).lower() and str(backend).lower() == "marlin"
        for quantization_key, backend in per_quant.items()
    )
    if str(default_backend).lower() == "marlin" or fp8_marlin_override:
        raise ValueError(
            "CUDA Beam online FP8 W8A8 does not support linear_backend='marlin', "
            "which can select a weight-only W8A16 kernel"
        )

    from vllm.platforms import current_platform

    if current_platform.is_cuda() and not current_platform.has_device_capability(89):
        raise ValueError(
            "CUDA Beam online FP8 W8A8 requires compute capability 8.9 or newer; "
            "older GPUs can fall back to a weight-only kernel"
        )
