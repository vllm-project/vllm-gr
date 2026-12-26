# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Request-local ancestry and append-only GDN updates for eager Beam Decode."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class UpdateLog:
    """Per-layer records indexed by [decode step, request, input beam]."""

    raw: torch.Tensor  # BF16 pre-convolution input
    decay: torch.Tensor  # FP32 per head
    delta: torch.Tensor  # FP32 per value
    key: torch.Tensor  # FP32 per key

    @classmethod
    def allocate(
        cls, state: torch.Tensor, conv: torch.Tensor, steps: int, width: int
    ) -> "UpdateLog":
        batch, heads, values, keys = state.shape
        shape = (steps, batch, width)
        return cls(
            conv.new_empty((*shape, conv.size(1))),
            state.new_empty((*shape, heads)),
            state.new_empty((*shape, heads, values)),
            state.new_empty((*shape, heads, keys)),
        )


def ancestors(
    parents: torch.Tensor,
    active: torch.Tensor,
    previous: list[torch.Tensor],
    *,
    by_path: bool = False,
) -> torch.Tensor:
    """Resolve branch-local records once for all GDN layers.

    The Prefill selection in parents[:, 0] has no Decode record. To replay
    Decode t, follow parents[:, t] back to the input rows of Decode t-1,
    then walk to Decode 0. Dynamic Beam has already gathered the full
    path into each winner, so in that case read each column directly.
    Inactive rows can contain arbitrary parent IDs.
    """
    step = len(previous)
    width = active.size(1)
    if step >= parents.size(1) or parents[:, 0].shape != active.shape:
        raise ValueError("OneLA history does not match the Beam state")
    history = torch.empty((step, *active.shape), dtype=torch.long, device=active.device)
    row = torch.arange(width, device=active.device).expand_as(active)
    for t in range(step, 0, -1):
        parent = (parents[:, t] if by_path else parents[:, t].gather(1, row)).long()
        valid = (parent >= 0) & (parent < previous[t - 1].size(1))
        row = torch.where(active & valid, parent, 0)
        # Reject stale or unwritten records before any layer uses a parent
        # as a pointer offset. Inactive rows never propagate their sentinel.
        torch._assert_async(
            (~active | (valid & previous[t - 1].gather(1, row))).all(),
            "Invalid OneLA parent",
        )
        history[t - 1].copy_(row)
    return history
