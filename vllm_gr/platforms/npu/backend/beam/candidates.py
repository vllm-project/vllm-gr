# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Full-vocabulary and SID candidate selection on Ascend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm_gr.constraints.backend import ConstraintOutput

if TYPE_CHECKING:
    from ..ops.triton.candidate_topk import CandidateWorkspace
    from .projection import StageVocabulary


def select_unconstrained_candidates(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    *,
    workspace: CandidateWorkspace | None = None,
) -> ConstraintOutput:
    """Select from the full finite vocabulary with stable global-ID ties."""
    if logits.ndim != 2 or min(logits.shape) < 1:
        raise ValueError("logits must be a nonempty [rows, vocab] tensor")
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("logits must use float16, bfloat16, or float32")
    rows, vocab_size = logits.shape
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be positive")
    if temperatures.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("temperatures must use float16, bfloat16, or float32")
    if (
        temperatures.device != logits.device
        or temperatures.ndim != 1
        or temperatures.numel() not in (1, rows)
    ):
        raise ValueError("temperatures must be one or one per row on logits.device")

    if logits.device.type == "npu":
        from ..ops.triton.candidate_topk import select_npu_candidates

        return ConstraintOutput(
            *select_npu_candidates(logits, temperatures, top_k, workspace=workspace)
        )

    # Host/reference execution retains the original stable FP32 oracle.
    temperature = temperatures.float().reshape(-1, 1)
    divisors = torch.where(temperature == 0, torch.ones_like(temperature), temperature)
    scores = logits.float().masked_fill(~torch.isfinite(logits), -float("inf"))
    scores, ids = torch.sort(scores, dim=-1, descending=True, stable=True)
    maximum = scores[:, :1]
    maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    # Center before scaling small temperatures; scale first for large ones
    # to avoid overflow from subtracting extreme mixed-sign logits.
    large = divisors.clamp_min(1.0)
    centered = scores / large - maximum / large
    scores = torch.where(
        centered == 0, torch.zeros_like(centered), centered / divisors.clamp_max(1.0)
    )
    normalizer = torch.logsumexp(scores, dim=-1, keepdim=True)
    normalizer = torch.where(torch.isfinite(normalizer), normalizer, torch.zeros_like(normalizer))
    count = min(top_k, vocab_size)
    selected = scores[:, :count]
    valid = torch.isfinite(selected)
    logprobs = (selected - normalizer).masked_fill(~valid, -float("inf"))
    token_ids = torch.zeros((rows, top_k), dtype=torch.int32, device=logits.device)
    output_scores = torch.full(
        (rows, top_k), -float("inf"), dtype=torch.float32, device=logits.device
    )
    valid_mask = torch.zeros((rows, top_k), dtype=torch.bool, device=logits.device)
    token_ids[:, :count].copy_(torch.where(valid, ids[:, :count], 0).to(torch.int32))
    output_scores[:, :count].copy_(logprobs)
    valid_mask[:, :count].copy_(valid)
    return ConstraintOutput(token_ids, output_scores, valid_mask)


def select_sid_stage_candidates(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    stage_index: int,
    stage_vocab: StageVocabulary,
    *,
    compact_logits: bool = False,
    workspace: CandidateWorkspace | None = None,
) -> ConstraintOutput:
    """Normalize over the entire current SID family, excluding projection padding."""
    if stage_index not in (0, 1, 2):
        raise ValueError("SID stage index must be 0, 1, or 2")
    ids = stage_vocab.stage_token_ids[stage_index]
    width = stage_vocab.vocab_size if compact_logits else stage_vocab.full_vocab_size
    if logits.ndim != 2 or logits.shape[1] != width or ids.device != logits.device:
        raise ValueError("SID logits do not match the stage vocabulary")
    selected = logits[:, : ids.numel()] if compact_logits else logits.index_select(1, ids)
    local = select_unconstrained_candidates(selected, temperatures, top_k, workspace=workspace)
    mapped = ids.index_select(0, local.token_ids.flatten().to(torch.int64))
    mapped = mapped.reshape_as(local.token_ids).to(torch.int32)
    return ConstraintOutput(
        torch.where(local.valid_mask, mapped, 0), local.logprobs, local.valid_mask
    )
