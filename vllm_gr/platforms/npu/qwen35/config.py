# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-NPU configuration and request checks for Qwen3.5 Beam."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

import torch

from vllm_gr.config import GRConfig
from vllm_gr.models.beam_model_spec import BeamModelSpec, FullAttentionLayerSpec, GDNLayerSpec
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.v1.beam.admission import validate_fixed_prefill_widths

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def is_qwen35_hybrid(config: Any) -> bool:
    """Select native defaults before the shared Beam model validation runs."""
    model = getattr(config, "model_config", None)
    return bool(getattr(model, "is_hybrid", False)) and getattr(
        getattr(model, "hf_config", None), "model_type", None
    ) in ("qwen3_5", "qwen3_5_text")


def supports_dense(model: Any, spec: BeamModelSpec) -> bool:
    """Check the 0.8B layout required by the Ascend kernels."""
    text = model.hf_text_config
    return (
        spec.text_model_type == "qwen3_5_text"
        and not spec.is_moe
        and len(spec.layers) == 24
        # KV sizing reads the HF defaults, while execution uses per-layer overrides.
        and getattr(text, "num_attention_heads", None) == 8
        and getattr(text, "num_key_value_heads", None) == 2
        and getattr(text, "head_dim", None) == 256
        and getattr(text, "hidden_size", None) == 1024
        and getattr(text, "intermediate_size", None) == 3584
        and not getattr(text, "linear_allow_neg_eigval", False)
        and getattr(text, "output_gate_type", "silu") in ("silu", "swish")
        and all(
            layer
            == (
                FullAttentionLayerSpec(i, 8, 2, 256)
                if i % 4 == 3
                else GDNLayerSpec(i, 16, 16, 128, 128, 4)
            )
            for i, layer in enumerate(spec.layers)
        )
    )


def validate_state_dtypes(config: VllmConfig) -> None:
    """Check native vLLM state dtypes before allocating Beam-owned GDN state."""
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    if config.model_config.dtype != torch.bfloat16:
        raise ValueError("Qwen3.5 Beam requires BF16 execution")
    cache = config.cache_config
    # vLLM resolves the checkpoint's mamba_ssm_dtype before platform admission.
    conv, recurrent = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        config.model_config.dtype, cache.mamba_cache_dtype, cache.mamba_ssm_cache_dtype
    )
    if conv != torch.bfloat16 or recurrent != torch.bfloat16:
        raise ValueError(
            f"Qwen3.5 Beam requires BF16 convolution and recurrent state, got {conv} and "
            f"{recurrent}. Set mamba_cache_dtype='bfloat16' and mamba_ssm_cache_dtype='bfloat16'."
        )


def require_operator_bindings() -> None:
    """Check the native convolution before loading the model."""
    error = (
        "Qwen3.5 requires cann_ops_transformer.ops.causal_conv1d_fn. Check the CANN installation."
    )
    try:
        binding = getattr(import_module("cann_ops_transformer.ops"), "causal_conv1d_fn", None)
    except (ImportError, OSError) as exc:
        raise RuntimeError(error) from exc
    if not callable(binding):
        raise RuntimeError(error)


def validate_runtime(config: VllmConfig, device_type: str, worker_cls: str) -> None:
    if (
        config.device_config.device_type != device_type
        or config.parallel_config.worker_cls != worker_cls
    ):
        raise ValueError("Qwen3.5 Beam requires the native Ascend Worker")
    validate_state_dtypes(config)
    if config.scheduler_config.max_num_seqs != 1:
        raise ValueError("Qwen3.5 Beam requires max_num_seqs=1")
    if config.cache_config.enable_prefix_caching:
        raise ValueError("Qwen3.5 Beam requires enable_prefix_caching=False")


def validate_deployment(config, gr: GRConfig) -> None:
    """Validate the supported single-request eager execution plan."""
    plan = gr.deployment
    if 1 not in plan.beam_batch_sizes:
        raise ValueError("Qwen3.5 Beam requires 1 in gr.beam_batch_sizes")
    if gr.beam_worker_decision is False:
        raise ValueError("Qwen3.5 Beam on Ascend requires gr.worker_decision=True or unset")
    if gr.user_kv.enabled:
        raise ValueError("Qwen3.5 Beam does not support gr.user_kv")
    if not config.model_config.enforce_eager:
        raise ValueError("Qwen3.5 on Ascend requires enforce_eager=True")
    if gr.beam_max_decode_steps != 1:
        raise ValueError("Qwen3.5 Prefill admits one generated token")
    if gr.constraint is not None and gr.constraint.table is not None:
        raise ValueError("Qwen3.5 supports only full-vocabulary search")
    if len(set(plan.beam_width or ())) > 1 or len(set(plan.candidate_width or ())) > 1:
        raise ValueError("Qwen3.5 requires fixed Beam and candidate widths")


def validate_request(config, gr: GRConfig, request) -> None:
    if len(request.items) != 1:
        raise GRDeviceRequestError("Qwen3.5 Beam supports one prompt per request")
    if request.beam_params.max_tokens != 1:
        raise GRDeviceRequestError("Qwen3.5 Prefill admits one generated token")
    validate_fixed_prefill_widths(gr, request.beam_params)
