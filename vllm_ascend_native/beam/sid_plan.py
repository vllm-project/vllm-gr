# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Layout policy for fixed-width FULL Decode. No device imports here."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True, slots=True)
class Expansion:
    planes: int
    bands: tuple[tuple[int, int], ...]
    tail: int


def expansion(layers: int, steps: int) -> Expansion | None:
    """Expand a packed suffix into its final view without a second bank.

    One plane holds a layer's K or V across every batch, beam and head.
    The source starts at plane P and has S-1 history items per plane.
    A launch for [lo, hi) must end its writes before ANY unread source:
      S*hi <= P + (S-1)*lo.
    Save the last planes in the unused last slot of completed planes, then
    restore them before this step's K/V append overwrites that slot.
    """
    if layers <= 0 or steps not in (2, 3):
        return None
    planes = 2 * layers
    bands = []
    lo = 0
    while True:
        hi = lo + (planes - lo) // steps
        if hi == lo:
            return None
        bands.append((lo, hi))
        lo = hi
        tail = planes - lo
        if tail * (steps - 1) <= lo and tail <= max(steps - 1, planes // 7):
            return Expansion(planes, tuple(bands), tail)


def history_tile(width: int, live: int) -> int:
    """Both gather and tail restore require whole 32-row tiles.

    The two-slot gather can use a wider tile only if it divides the width.
    """
    if width <= 0 or width % 32:
        return 0
    return 64 if live == 2 and width % 64 == 0 else 32


def plan_for_bank(shape: tuple[int, ...]) -> Expansion | None:
    if len(shape) != 7:
        return None
    kv, layers, batch, width, heads, steps, dim = shape
    if not (
        kv == 2
        and layers > 0
        and batch > 0
        and history_tile(width, live=1)
        and heads > 0
        and dim == 128
        and kv * layers * batch * width * heads * steps * dim < 2**31
    ):
        return None
    return expansion(layers, steps)


def fixed_schedule(width: int, schedule, per_parent) -> bool:
    return all(w == width for w in (schedule or ())) and all(w == width for w in (per_parent or ()))


def layer_views(storage, layers):
    return {name: (storage[0, i], storage[1, i]) for i, name in enumerate(layers)}


def compact_views(storage, layers, plan: Expansion):
    """Key by one-based valid length. Final capacity uses the original bank."""
    kv, count, batch, width, heads, steps, dim = storage.shape
    unit = storage.numel() // steps
    names = tuple(layers)
    if len(names) != count or not storage.is_contiguous() or plan.planes != kv * count:
        raise ValueError("Invalid packed suffix binding")
    flat = storage.view(-1)
    views = {}
    for live in range(1, steps):
        offset = unit if live == steps - 1 else 0
        view = flat.narrow(0, offset, unit * live).view(kv, count, batch, width, heads, live, dim)
        views[live] = layer_views(view, names)
    return views


@dataclass(frozen=True, slots=True)
class CompactHistory:
    """The plan and its views always belong to the same captured suffix bank."""

    storage: torch.Tensor
    plan: Expansion
    views: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]]

    def advance(self, parents: torch.Tensor, live: int) -> None:
        from ..ops.triton.suffix_history import advance

        advance(self.storage, parents, live, self.plan)
