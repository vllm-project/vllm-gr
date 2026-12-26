# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-NPU configuration and request checks for Qwen3.5 MoE Beam."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm_gr.config import GRConfig
from vllm_gr.config.models import CONSTRAINT_TABLE_MAX_DECODE_STEPS
from vllm_gr.platforms.errors import GRDeviceRequestError

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def validate_state_dtypes(config: VllmConfig) -> None:
    """Check native vLLM state dtypes before allocating Beam-owned GDN state."""
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    if config.model_config.dtype != torch.bfloat16:
        raise ValueError("Qwen3.5 MoE Beam requires BF16 execution")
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


def validate_runtime(config: VllmConfig, device_type: str, worker_cls: str) -> None:
    if (
        config.device_config.device_type != device_type
        or config.parallel_config.worker_cls != worker_cls
    ):
        raise ValueError("Qwen3.5 MoE Beam requires the native Ascend Worker")
    validate_state_dtypes(config)
    if config.scheduler_config.max_num_seqs != 1:
        raise ValueError("Qwen3.5 MoE Beam requires max_num_seqs=1")
    if config.cache_config.enable_prefix_caching:
        raise ValueError("Qwen3.5 MoE Beam requires enable_prefix_caching=False")


def validate_deployment(config, gr: GRConfig) -> None:
    """Admit one complete prompt and the exact graph plan used by the hybrid decoder."""
    plan = gr.deployment
    if 1 not in plan.beam_batch_sizes:
        raise ValueError("Qwen3.5 MoE Beam requires 1 in gr.beam_batch_sizes")
    if gr.user_kv.enabled:
        raise ValueError("Qwen3.5 MoE Beam does not support gr.user_kv")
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
    width = gr.beam_max_width
    assert width is not None
    if (plan.beam_width is not None and plan.beam_width != (width,) * steps) or any(
        w != width for w in gr.beam_graph_widths or ()
    ):
        raise ValueError("Qwen3.5 graphs require a single fixed Beam width across all stages")
    if max(buckets[0], width) > config.scheduler_config.max_num_batched_tokens:
        raise ValueError("Qwen3.5 graph shape exceeds max_num_batched_tokens")
    if buckets[0] + steps > config.model_config.max_model_len:
        raise ValueError("Qwen3.5 graph prompt plus generation exceeds max_model_len")


def validate_request(config, gr: GRConfig, request) -> None:
    if len(request.items) != 1:
        raise GRDeviceRequestError("Qwen3.5 MoE Beam supports one prompt per request")
    if config.model_config.enforce_eager:
        return
    # The frontend has already appended any SID begin token.
    buckets = gr.deployment.prefill_token_buckets
    assert buckets and len(buckets) == 1
    tokens = request.items[0].request.prompt_token_ids
    if tokens is None or len(tokens) != buckets[0]:
        raise GRDeviceRequestError(f"Qwen3.5 graph requires exactly {buckets[0]} prompt tokens")
    params = request.beam_params
    if params.max_tokens != gr.beam_max_decode_steps:
        raise GRDeviceRequestError("Qwen3.5 graph requires three generation stages")
    width = gr.beam_max_width
    fixed = (width,) * gr.beam_max_decode_steps
    if params.beam_width != width or params.dynamic_beam_widths not in (None, fixed):
        raise GRDeviceRequestError(
            f"Qwen3.5 graph requires fixed Beam width {width} at every stage"
        )
