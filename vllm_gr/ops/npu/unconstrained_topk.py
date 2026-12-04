# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend entry point for native full-vocabulary candidate selection."""

from vllm_gr.ops.unconstrained_topk import select_unconstrained_candidates

__all__ = ["select_unconstrained_candidates"]
