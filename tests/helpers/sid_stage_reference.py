# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""FP32 reference for top-k over a masked full vocabulary."""

from collections.abc import Sequence

import torch


def masked_sid_topk(
    full_logits: torch.Tensor, allowed_ids: Sequence[int], top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return global IDs, temperature-one logprobs, and slot validity."""
    mask = torch.ones(full_logits.shape[-1], dtype=torch.bool, device=full_logits.device)
    mask[list(allowed_ids)] = False
    scores = torch.log_softmax(full_logits.float().masked_fill(mask, -torch.inf), dim=-1)
    sorted_scores, sorted_ids = scores.sort(dim=-1, descending=True, stable=True)

    shape = (full_logits.shape[0], top_k)
    ids = torch.zeros(shape, dtype=torch.int32, device=full_logits.device)
    logprobs = torch.full(shape, -torch.inf, dtype=torch.float32, device=full_logits.device)
    valid = torch.zeros(shape, dtype=torch.bool, device=full_logits.device)
    count = min(top_k, full_logits.shape[-1])
    keep = torch.isfinite(sorted_scores[:, :count])
    ids[:, :count] = sorted_ids[:, :count].masked_fill(~keep, 0)
    logprobs[:, :count] = sorted_scores[:, :count]
    valid[:, :count] = keep
    return ids, logprobs, valid
