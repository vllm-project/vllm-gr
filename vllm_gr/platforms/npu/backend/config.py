# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native execution options and device limits checked before allocation or dispatch."""

from collections.abc import Mapping

import torch

from vllm_gr.config import GRConfig, resolve_candidate_width

OPTIONS_KEY = "ascend_gr"
NPU_UNCONSTRAINED_MAX_GENERATED_TOKENS = 6
MAX_CONSTRAINED_TOP_K = 256


def read_execution_options(config):
    options = (config.additional_config or {}).get(OPTIONS_KEY, {})
    if isinstance(options, Mapping) and "stage_lm_head" in options:
        raise ValueError("ascend_gr.stage_lm_head has moved to gr.npu_stage_lm_head")
    if not isinstance(options, Mapping) or options.keys() - {
        "enable_static_kernel",
        "enable_super_kernel",
    }:
        raise ValueError("Unknown Ascend GR backend option")
    for key in ("enable_static_kernel", "enable_super_kernel"):
        if type(options.get(key, False)) is not bool:
            raise ValueError(f"Ascend {key} must be a boolean")
    return options


def validate_constraint_backend(*, device, dtype, max_top_k):
    if device.type != "npu" or dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Ascend constraints require NPU FP16/BF16")
    if not 1 <= max_top_k <= MAX_CONSTRAINED_TOP_K:
        raise ValueError("Ascend Constraint Top-K supports at most 256 candidates")


def validate_unconstrained_steps(gr: GRConfig, max_tokens: int = 0) -> None:
    if max(gr.beam_max_decode_steps, max_tokens) > NPU_UNCONSTRAINED_MAX_GENERATED_TOKENS:
        raise ValueError(
            "NPU unconstrained beam_search supports "
            f"1..{NPU_UNCONSTRAINED_MAX_GENERATED_TOKENS} generated tokens"
        )


def candidate_capacity(gr: GRConfig) -> int:
    """The number of columns allocated for each Beam row."""
    assert gr.beam_max_width is not None
    return max(gr.beam_max_width, resolve_candidate_width(gr))
