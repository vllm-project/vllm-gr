# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Materialize one request's dense ranking scores on the host."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.logprobs import PromptLogprobs


def make_ranking_prompt_logprobs(
    candidate_ids: torch.Tensor, candidate_scores: torch.Tensor
) -> PromptLogprobs:
    """Return one position per candidate, preserving input order and duplicate IDs."""
    for column in (candidate_ids, candidate_scores):
        if column.device.type != "cpu" or not (
            column.ndim == 1 or (column.ndim == 2 and column.shape[1] == 1)
        ):
            raise ValueError("Expected a CPU ranking column of shape [K] or [K, 1]")
    if candidate_ids.numel() != candidate_scores.numel():
        raise ValueError("Expected one score per candidate ID")
    if (
        candidate_ids.dtype not in (torch.int32, torch.int64)
        or not candidate_scores.is_floating_point()
    ):
        raise TypeError("Expected int32 or int64 candidate IDs and floating-point scores")

    from vllm.logprobs import Logprob, create_prompt_logprobs

    ids = candidate_ids.flatten().tolist()
    scores = candidate_scores.float().flatten().tolist()
    result = create_prompt_logprobs(flat_logprobs=False)
    # Ranking carries raw scores, without a vocabulary rank or decoded token.
    for token_id, score in zip(ids, scores, strict=True):
        result.append({token_id: Logprob(score, rank=0)})
    return result
