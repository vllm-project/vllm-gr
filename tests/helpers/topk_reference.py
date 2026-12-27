# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared CPU FP32 reference for stable Top-K with flat-index tie-breaking."""

from __future__ import annotations

import torch


def stable_beam_topk_reference(
    parent: torch.Tensor,
    local: torch.Tensor,
    valid: torch.Tensor | None,
    batch: int,
    width: int,
    candidate_width: int,
    winners: int,
    *,
    mask_invalid_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact request-level Top-K in CPU FP32 with flat-index tie-breaking.

    Candidate scores are formed as ``parent + local`` in FP32 and flattened per
    request. Ties are broken by ascending request-local flat index. Invalid
    candidates (``~valid``) and ``NaN`` scores are masked to ``-inf``, and
    negative zero is canonicalized to ``+0.0``.

    When ``mask_invalid_indices`` is ``True``, invalid candidates are excluded
    before ranking and any unfilled output slots receive score ``-inf`` and
    index ``-1``.
    """
    scores = parent.cpu().float().reshape(batch, width, 1) + local.cpu().float().reshape(
        batch, width, candidate_width
    )
    scores = scores.reshape(batch, -1)
    available = (
        torch.ones_like(scores, dtype=torch.bool)
        if valid is None
        else valid.cpu().reshape(batch, -1)
    )
    scores = scores.masked_fill(scores.isnan() | ~available, -float("inf"))
    scores = torch.where(scores == 0.0, 0.0, scores)
    expected_scores = torch.full((batch, winners), -float("inf"), dtype=torch.float32)
    expected_indices = torch.full((batch, winners), -1, dtype=torch.int32)
    for request in range(batch):
        # The input order breaks score ties by ascending request-local flat index.
        indices = torch.arange(scores.shape[1])
        if mask_invalid_indices:
            indices = indices[available[request]]
        row_scores = scores[request, indices]
        order = torch.argsort(row_scores, descending=True, stable=True)[:winners]
        count = order.numel()
        expected_scores[request, :count] = row_scores[order]
        expected_indices[request, :count] = indices[order].to(torch.int32)
    return expected_scores, expected_indices
