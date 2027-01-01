# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Per-parent candidate selection over tensor-parallel vocabulary shards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from vllm_gr.constraints.backend import (
    ConstraintOutput,
    SelectionRequest,
    SelectionResult,
    result_from_output,
)
from vllm_gr.constraints.scoring import center_and_scale, validate_temperature_shape


class _TPGroup(Protocol):
    def all_gather(self, tensor: torch.Tensor, /, dim: int = -1) -> torch.Tensor: ...


@dataclass(frozen=True, slots=True)
class ShardCandidates:
    """One rank's scoring window. Preparing it never communicates."""

    logits: torch.Tensor
    token_ids: torch.Tensor
    eligible: torch.Tensor | None = None


def select_shard(
    local: ShardCandidates,
    request: SelectionRequest,
    *,
    group: _TPGroup,
    need_counts: bool = True,
) -> SelectionResult:
    """All ranks enter once per parent batch, including empty local windows."""
    output = distributed_topk(
        local.logits,
        local.token_ids,
        request.temperatures,
        request.top_k,
        group=group,
        eligible=local.eligible,
    )
    counts = output.valid_mask.sum(dim=1, dtype=torch.int32) if need_counts else None
    return result_from_output(output, counts)


def _first_k(
    values: torch.Tensor, ids: torch.Tensor, k: int, *, constrained: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    # Earlier tiles and lower ranks own smaller IDs. A stable merge preserves
    # that order even at the cutoff, where torch.topk can drop the wrong tie.
    scores, order = torch.sort(values, dim=1, descending=True, stable=True)
    if constrained:
        # Even a legal -inf score must precede padding. ID -1 marks only
        # structurally missing children and never travels back to the runner.
        ranked_ids = ids.gather(1, order)
        positions = (ranked_ids < 0).int().argsort(dim=1, stable=True)[:, :k]
        return scores.gather(1, positions), ranked_ids.gather(1, positions)
    return scores[:, :k].contiguous(), ids.gather(1, order[:, :k])


def distributed_topk(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    *,
    group: _TPGroup,
    eligible: torch.Tensor | None = None,
) -> ConstraintOutput:
    """Select K candidates per row, leaving cross-parent pruning to the runner.

    The unpadded columns of all ranks in rank order form the scoring window
    in increasing global token-ID order. Trie eligibility affects winners only.
    Even a rank with no columns participates in all three collectives.
    """
    if logits.ndim != 2 or logits.shape[0] == 0 or type(top_k) is not int or top_k < 1:
        raise ValueError("expected a nonempty batch of logit rows and positive top_k")
    rows, width = logits.shape
    if token_ids.shape != (width,) or token_ids.device != logits.device:
        raise ValueError("each local column requires a global token ID on the logits device")
    if eligible is not None and (
        eligible.shape != logits.shape
        or eligible.dtype != torch.bool
        or eligible.device != logits.device
    ):
        raise ValueError("eligibility must be a boolean mask matching the local logits")
    validate_temperature_shape(temperatures, rows)
    temp = temperatures.to(device=logits.device, dtype=torch.float32).reshape(-1, 1)
    if temp.numel() == 0:
        temp = temp.new_ones((1, 1))
    divisors = torch.where(temp == 0, 1.0, temp)

    # Bound the sort and FP32 scratch independently of vocabulary size.
    tile = max(1, min(4096, (1 << 22) // rows))
    maxima = logits.new_full((rows, 1), -torch.inf, dtype=torch.float32)
    winners = maxima.expand(rows, top_k)
    ids = token_ids.new_full((rows, top_k), -1, dtype=torch.int32)
    for start in range(0, width, tile):
        span = slice(start, start + tile)
        values = logits[:, span].float()
        if eligible is None:
            values = values.masked_fill(~torch.isfinite(values), -torch.inf)
        maxima = torch.maximum(maxima, values.amax(dim=1, keepdim=True))
        tokens = token_ids[span].to(torch.int32).expand(rows, -1)
        if eligible is not None:
            # Rank NaNs last, but preserve the original window's error signal.
            values = values.masked_fill(torch.isnan(values), -torch.inf)
            tokens = tokens.masked_fill(~eligible[:, span], -1)
        winners, ids = _first_k(
            torch.cat((winners, values), dim=1),
            torch.cat((ids, tokens), dim=1),
            top_k,
            constrained=eligible is not None,
        )

    # Center every shard at exactly the same logit before dividing by T.
    # Gathering one maximum per row also covers an entirely masked local Trie.
    maxima = group.all_gather(maxima, dim=-1).amax(dim=1, keepdim=True)
    mass = torch.zeros_like(maxima)
    correction = torch.zeros_like(maxima)
    for start in range(0, width, tile):
        values = logits[:, start : start + tile].float()
        if eligible is None:
            values = values.masked_fill(~torch.isfinite(values), -torch.inf)
        # Reduce at most 64 terms at a time so a dominant token cannot absorb
        # a long tail before the tile reaches the compensated accumulator.
        terms = center_and_scale(values, maxima, divisors).exp_()
        if terms.shape[1] > 64:
            if pad := -terms.shape[1] % 64:
                terms = torch.nn.functional.pad(terms, (0, pad))
            terms = terms.view(rows, -1, 64).sum(dim=2)
        partial = terms.sum(dim=1, keepdim=True)
        # Kahan summation keeps small tiles from rounding away after a dominant logit.
        if start == 0:
            mass = partial
            continue
        partial.sub_(correction)
        total = mass + partial
        correction = (total - mass).sub_(partial)
        mass = total

    packet = group.all_gather(torch.cat((mass, winners), dim=1), dim=-1)
    packet = packet.reshape(rows, -1, top_k + 1)
    normalizer = packet[:, :, 0].sum(dim=1, keepdim=True).log_()
    ids = group.all_gather(ids, dim=-1)
    values, ids = _first_k(
        packet[:, :, 1:].reshape(rows, -1), ids, top_k, constrained=eligible is not None
    )
    scores = center_and_scale(values, maxima, divisors, top_k=top_k)
    valid = torch.isfinite(scores) if eligible is None else ids >= 0
    scores.sub_(normalizer).masked_fill_((maxima == -torch.inf) | ~valid, -torch.inf)
    if eligible is not None:
        scores.masked_fill_((torch.isnan(maxima) | (maxima == torch.inf)) & valid, torch.nan)
    return ConstraintOutput(torch.where(valid, ids, 0), scores, valid)
