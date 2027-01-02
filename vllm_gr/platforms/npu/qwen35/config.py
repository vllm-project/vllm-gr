# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-NPU configuration and request checks for Qwen3.5 Beam."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

import torch

from vllm_gr.config import GRConfig
from vllm_gr.config.models import CONSTRAINT_TABLE_MAX_DECODE_STEPS
from vllm_gr.models.beam_model_spec import BeamModelSpec, FullAttentionLayerSpec, GDNLayerSpec

# The terminal step consumes the first transition without producing a new state.
MAX_DELTA_DECODE_STEPS = 2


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
    """Check both convolution bindings before loading the model."""
    try:
        ops = import_module("cann_ops_transformer.ops")
    except (ImportError, OSError) as exc:
        raise RuntimeError("Qwen3.5 requires cann_ops_transformer.ops") from exc
    for name in ("causal_conv1d_fn", "causal_conv1d_update"):
        if not callable(getattr(ops, name, None)):
            raise RuntimeError(f"Qwen3.5 requires cann_ops_transformer.ops.{name}")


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


def graph_widths(gr: GRConfig) -> tuple[int, ...]:
    """Return the retained widths, including the final output count."""
    widths = getattr(gr.deployment, "beam_width", None)
    if widths is not None:
        if len(widths) != gr.beam_max_decode_steps:
            raise ValueError("Qwen3.5 graphs require one width for every generation stage")
        return widths
    width = gr.beam_max_width
    assert width is not None
    return (width,) * gr.beam_max_decode_steps


def graph_input_widths(widths: tuple[int, ...], budget: int) -> tuple[int, ...]:
    """The last selection returns paths without a subsequent model invocation."""
    inputs = widths[:-1]
    if any(width > budget for width in inputs):
        raise ValueError("Qwen3.5 Decode input exceeds max_num_batched_tokens")
    return inputs


def validate_deployment(config, gr: GRConfig) -> None:
    """Admit one complete prompt and the exact graph plan used by the hybrid decoder."""
    plan = gr.deployment
    if 1 not in plan.beam_batch_sizes:
        raise ValueError("Qwen3.5 Beam requires 1 in gr.beam_batch_sizes")
    if gr.beam_worker_decision is False:
        raise ValueError("Qwen3.5 Beam on Ascend requires gr.worker_decision=True or unset")
    if gr.user_kv.enabled:
        raise ValueError("Qwen3.5 Beam does not support gr.user_kv")
    if config.model_config.enforce_eager:
        return
    if not (gr.beam_graph_active and plan.prefill_graph_enabled):
        raise ValueError("Qwen3.5 requires both Prefill and Beam graphs or enforce_eager=True")
    if plan.beam_batch_sizes != (1,):
        raise ValueError("Qwen3.5 graphs require gr.beam_batch_sizes=[1]")
    buckets = plan.prefill_token_buckets or ()
    if len(buckets) != 1 or plan.prefill_kv_bound is not None or plan.npu_bsnd_capture_specs:
        raise ValueError("Qwen3.5 graphs require one exact TND gr.prefill_token_buckets entry")
    steps = gr.beam_max_decode_steps
    if steps != CONSTRAINT_TABLE_MAX_DECODE_STEPS:
        raise ValueError("Qwen3.5 graphs require three generation stages")
    budget = config.scheduler_config.max_num_batched_tokens
    inputs = graph_input_widths(graph_widths(gr), budget)
    if any(w not in inputs for w in gr.beam_graph_widths or ()):
        raise ValueError("Qwen3.5 graph widths must match the scheduled Decode inputs")
    if buckets[0] > budget:
        raise ValueError("Qwen3.5 graph shape exceeds max_num_batched_tokens")
    # Qwen3.5 admits only whole prompts, without prefix caching or chunking.
    scheduled = getattr(config.scheduler_config, "max_num_scheduled_tokens", None)
    if scheduled is not None and buckets[0] > scheduled:
        raise ValueError("Qwen3.5 Prefill bucket exceeds max_num_scheduled_tokens")
    if buckets[0] + steps > config.model_config.max_model_len:
        raise ValueError("Qwen3.5 graph prompt plus generation exceeds max_model_len")
