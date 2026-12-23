# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend Beam limits checked before allocation or dispatch."""

from vllm_gr.config import GRConfig, resolve_candidate_width

NPU_UNCONSTRAINED_MAX_GENERATED_TOKENS = 6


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
