# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Fixed-width Beam decisions and in-place suffix reordering with xLLM."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F

from vllm_gr.config.models import TRIE_TABLE_FORMAT, runtime_constraint_table

from ..beam_state import BeamState, PackedSuffixKV
from .xllm import require_ops

if TYPE_CHECKING:
    from vllm_gr.config import GRConfig


class BeamDecision(NamedTuple):
    state: BeamState
    parent_indices: torch.Tensor
    group_prefix_sums: torch.Tensor | None = None


def _final_width_aligned(width: int) -> bool:
    return width % 32 == 0


def supports_xllm_beam(
    gr: GRConfig,
    batch_size: int,
    width: int,
    candidate_width: int,
    widths: tuple[int, ...] | None,
    per_parent_widths: tuple[int, ...] | None,
    result_width: int,
    *,
    is_last: bool,
    suffix_shape: tuple[int, ...],
) -> bool:
    """Choose the fixed-width Decode path before allocating reorder scratch."""
    if (
        not gr.npu_xllm_beam_decision
        or not 0 < batch_size <= 48
        or not 0 < width <= 1024
        or candidate_width != width
        or result_width != width
        or any(w != width for w in widths or ())
        or any(k != width for k in per_parent_widths or ())
    ):
        return False
    table = runtime_constraint_table(gr)
    if table is not None and table.format == TRIE_TABLE_FORMAT:
        return False
    if is_last:
        # K == W == R, so the final selector's merge buffer fits. No KV copy.
        return _final_width_aligned(width)
    if width > 128 or width % 8:
        return False
    # SelectUnsharedKV tiles by head but copies the full physical history.
    heads, slots, head_dim = suffix_shape
    plane_bytes = 95 * 1024
    head_bytes = head_dim * 2  # BF16 or FP16
    copy_heads = min(heads, plane_bytes // head_bytes)
    return copy_heads > 0 and copy_heads * slots * head_bytes <= plane_bytes


def select_xllm_beams(
    previous: BeamState,
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    is_last: bool,
    track_parents: bool = True,
    mask_candidates: bool = True,
) -> BeamDecision:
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
    if is_last:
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
    history = None
    # Unaligned widths finish with advance_beams, which consumes parent history.
    if track_parents or (not is_last and not _final_width_aligned(width)):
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
    return BeamDecision(state, parents, prefix)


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
