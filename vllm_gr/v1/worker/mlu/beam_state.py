# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Device-resident state for one eager, three-token constrained Beam request."""

from __future__ import annotations

import torch

from vllm_gr.constraints.backend import ConstraintBackend, ConstraintMetadata
from vllm_gr.platforms.mlu.profile import MLU_BEAM_STEPS
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchFailure,
    BeamOutputOptions,
    BeamOutputSequence,
)


class MLUBeamState:
    """Carry raw prefixes, scores and parent history between model forwards.

    Prefill supplies one row. Each Decode supplies `beam_width` physical rows,
    with valid rows followed by zero-padded inactive rows. The canonical
    single Trie supplies distinct legal children per parent, so distinct
    prefixes remain distinct through the last stage.
    """

    def __init__(self, *, device: torch.device, beam_width: int, temperature: float) -> None:
        if beam_width < 1:
            raise ValueError("Beam width must be positive")
        self.beam_width = beam_width
        self._step = 0
        self._active_count = 1
        self._prefixes = torch.zeros((beam_width, MLU_BEAM_STEPS), dtype=torch.int32, device=device)
        self._parent_history = torch.zeros_like(self._prefixes)
        self._scores = torch.zeros(beam_width, dtype=torch.float32, device=device)
        self._temperature = torch.tensor([temperature], dtype=torch.float32, device=device)
        self.input_ids = torch.zeros(beam_width, dtype=torch.int32, device=device)
        self.parent_ids = torch.zeros_like(self.input_ids)
        self.active_mask = torch.zeros(beam_width, dtype=torch.bool, device=device)
        self.active_mask[0] = True

    @property
    def device_memory_bytes(self) -> int:
        """Persistent storage owned by an active Beam state."""
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                self._prefixes,
                self._parent_history,
                self._scores,
                self._temperature,
                self.input_ids,
                self.parent_ids,
                self.active_mask,
            )
        )

    @torch.no_grad()
    def advance(
        self, logits: torch.Tensor, backend: ConstraintBackend, *, item_index: int
    ) -> BeamBatchFailure | None:
        """Advance one stage and read one bounded control value for the receipt."""
        step = self._step
        if step == MLU_BEAM_STEPS:
            raise RuntimeError("Beam generation already completed")
        rows = self.beam_width if step else 1
        if logits.ndim != 2 or logits.shape[0] != rows or logits.device != self._prefixes.device:
            raise ValueError(f"MLU Beam expected {rows} logits rows on {self._prefixes.device}")
        candidates = backend.select(
            logits,
            ConstraintMetadata(self._prefixes[:rows], self._temperature, step, self.beam_width),
        )

        active = self.active_mask[:rows]
        allowed = candidates.valid_mask & active[:, None]
        scores = self._scores[:rows, None] + candidates.logprobs
        viable = allowed & scores.isfinite()
        # Inspect the full window even when the trie returns zero legal tokens.
        # A structurally legal -inf logprob only removes that candidate.
        poisoned = ((logits.isnan() | logits.eq(float("inf"))).any(dim=1) & active).any()
        poisoned = poisoned | (allowed & (scores.isnan() | scores.eq(float("inf")))).any()
        count = viable.sum(dtype=torch.int32).clamp_max(self.beam_width)
        status = int(count.masked_fill(poisoned, -1).item())
        if status == -1:
            return BeamBatchFailure(
                "beam_device_error", "Invalid numerical value in active Beam row", item_index
            )
        if status == 0:
            return BeamBatchFailure("no_valid_beams", "No viable Beam candidates", item_index)

        self._select(candidates.token_ids, scores, viable, step)
        self._step += 1
        self._active_count = status
        return None

    def _select(
        self, token_ids: torch.Tensor, scores: torch.Tensor, viable: torch.Tensor, step: int
    ) -> None:
        candidate_width = scores.shape[1]
        scores = scores.masked_fill(~viable, float("-inf")).flatten()
        # Flattening orders equal scores by parent * K + candidate rank.
        order = scores.argsort(descending=True, stable=True)[: self.beam_width]
        if step < MLU_BEAM_STEPS - 1:
            ranked_parents = order // candidate_width
            group_key = ranked_parents.float().masked_fill(
                ~viable.flatten().index_select(0, order), self.beam_width
            )
            order = order.index_select(0, group_key.argsort(stable=True))

        active = viable.flatten().index_select(0, order)
        parents = (order // candidate_width).masked_fill(~active, 0)
        tokens = token_ids.flatten().index_select(0, order).masked_fill(~active, 0)
        prefixes = self._prefixes.index_select(0, parents)
        prefixes[:, step] = tokens
        history = self._parent_history.index_select(0, parents)
        history[:, step] = parents

        self._prefixes.copy_(prefixes.masked_fill(~active[:, None], 0))
        self._parent_history.copy_(history.masked_fill(~active[:, None], 0))
        self._scores.copy_(scores.index_select(0, order))
        self.active_mask.copy_(active)
        self.input_ids.copy_(tokens)
        self.parent_ids.copy_(parents)

    def final_sequences(self, options: BeamOutputOptions) -> tuple[BeamOutputSequence, ...]:
        """Copy only requested terminal paths, already in global rank order."""
        if self._step != MLU_BEAM_STEPS:
            raise RuntimeError("Beam generation is incomplete")
        count = min(self._active_count, options.num_return_sequences)
        tokens = self._prefixes[:count].cpu().tolist()
        parents = (
            self._parent_history[:count].cpu().tolist()
            if options.include_parent_beam_indices
            else [()] * count
        )
        scores = (
            self._scores[:count].cpu().tolist()
            if options.include_cumulative_logprob
            else [None] * count
        )
        return tuple(
            BeamOutputSequence(tuple(path), score, tuple(parent_path), "length", None)
            for path, score, parent_path in zip(tokens, scores, parents)
        )
