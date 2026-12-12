# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Fixed-width Beam decisions and in-place suffix reordering with xLLM."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..beam_state import BeamState, PackedSuffixKV
from .xllm import require_ops


def supports_xllm_beam(
    batch_size: int,
    width: int,
    candidate_width: int,
    widths: tuple[int, ...] | None,
    per_parent_widths: tuple[int, ...] | None,
    result_width: int,
) -> bool:
    """Use the native group decision only for its fixed-width ABI."""
    return (
        0 < batch_size <= 48
        and 0 < width <= 1024
        and candidate_width == width == result_width
        and (per_parent_widths is None or all(k == width for k in per_parent_widths))
        and (widths is None or all(w == width for w in widths))
    )


def select_xllm_beams(
    previous: BeamState,
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    is_last: bool,
    track_parents: bool = True,
    mask_candidates: bool = True,
) -> tuple[BeamState, torch.Tensor, torch.Tensor | None]:
    """Keep native grouped order until the last, score-ranked stage."""
    batch, width, step = previous.sequences.shape
    # BeamState already encodes invalid cumulative scores as -inf. Native
    # unconstrained/SID candidate selection does the same for candidate scores;
    # the external constraint operator exposes a separate validity mask.
    candidates = logprobs.float()
    if mask_candidates:
        candidates = candidates.masked_fill(~valid_mask | ~torch.isfinite(logprobs), -float("inf"))
    # xLLM reads history using the exact physical current_step + 1 stride.
    sequence = F.pad(previous.sequences, (0, 1)).contiguous()
    args = (
        previous.scores.reshape(-1, 1),
        token_ids.contiguous(),
        candidates.contiguous(),
        sequence,
    )
    prefix = None
    if is_last and width % 32 == 0:
        ops = require_ops("beam_search_rec_final_select")
        _, parents, scores, sequences = ops.beam_search_rec_final_select(*args, step, width)
    else:
        ops = require_ops("beam_search_group")
        _, parents, scores, prefix, sequences = ops.beam_search_group(*args, step, width)

    offsets = torch.arange(batch, dtype=torch.int32, device=token_ids.device)[:, None] * width
    parents = parents.reshape(batch, width).to(torch.int32) - offsets
    scores = scores.reshape(batch, width)
    if prefix is not None:
        prefix = prefix.reshape(batch, width).to(torch.int32) - offsets

    safe_parents = parents.to(torch.long).clamp(0, width - 1)
    valid = (
        torch.isfinite(scores)
        & (parents >= 0)
        & (parents < width)
        & previous.valid_mask.gather(1, safe_parents)
    )
    scores = scores.masked_fill(~valid, -float("inf"))
    if is_last and prefix is not None:
        # Group is the final selector for unaligned result widths; its output
        # is grouped by source rather than ranked by score.
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        parents = parents.gather(1, order)
        scores = scores.gather(1, order)
        sequences = sequences.gather(1, order.unsqueeze(-1).expand_as(sequences))
        valid = valid.gather(1, order)
        safe_parents = safe_parents.gather(1, order)

    history = None
    if track_parents:
        assert previous.parent_history is not None
        history = previous.parent_history.gather(1, safe_parents.unsqueeze(-1).expand(-1, -1, step))
        history = torch.cat((history, safe_parents.unsqueeze(-1)), dim=-1)
        history = history.masked_fill(~valid.unsqueeze(-1), 0)
    state = BeamState(
        sequences.masked_fill(~valid.unsqueeze(-1), 0),
        scores,
        history,
        valid,
    )
    # Retain the physical group mapping even for invalid logical winners: the
    # native KV operator consumes the corresponding grouped prefix sums.
    return state, parents, None if is_last else prefix


def reorder_xllm_suffix(
    suffix: PackedSuffixKV,
    parents: torch.Tensor,
    prefix: torch.Tensor,
    decode_step: int,
) -> None:
    """Reorder every layer's active same-width K/V bank in place."""
    keys, values = zip(*suffix.caches.values(), strict=True)
    slots = torch.arange(suffix.batch_size, dtype=torch.int32, device=parents.device)
    ops = require_ops("select_unshared_kv")
    ops.select_unshared_kv(
        parents.to(torch.int32).reshape(-1).contiguous(),
        list(keys),
        list(values),
        slots,
        prefix.to(torch.int32).reshape(-1).contiguous(),
        decode_step + 1,
        suffix.beam_width,
        len(keys),
    )
