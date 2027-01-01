# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Rank-zero Beam decisions, synchronized before any history or KV gather."""

from __future__ import annotations

from typing import Any, Protocol

import torch


class BroadcastGroup(Protocol):
    world_size: int

    def broadcast(self, tensor: torch.Tensor, /, src: int = 0) -> object: ...


def broadcast_rows(group: BroadcastGroup, *tensors: torch.Tensor | None) -> None:
    for tensor in tensors:
        if tensor is None or not tensor.numel():
            continue
        buffer = tensor.contiguous()
        group.broadcast(buffer, src=0)
        if buffer is not tensor:
            tensor.copy_(buffer)


class DecisionSync:
    """Bind the TP group once and define the collective order for each Beam path."""

    @classmethod
    def for_runner(cls, runner: Any) -> DecisionSync:
        parallel = getattr(getattr(runner, "vllm_config", None), "parallel_config", None)
        tp = getattr(parallel, "tensor_parallel_size", 1)
        if tp == 1:
            return LOCAL_DECISIONS
        from vllm.distributed import get_tp_group

        return cls(tp, get_tp_group())

    def __init__(self, tp_size: int, group: BroadcastGroup | None) -> None:
        if tp_size < 1 or tp_size != (group.world_size if group is not None else 1):
            raise ValueError("Beam decision synchronization requires a matching TP group")
        self.tp_size = tp_size
        self.group = group if tp_size > 1 else None

    def _broadcast(self, *tensors: torch.Tensor | None) -> None:
        if self.group is not None:
            broadcast_rows(self.group, *tensors)

    def ascend(
        self,
        *,
        sequences: torch.Tensor,
        scores: torch.Tensor,
        valid_mask: torch.Tensor,
        parent_history: torch.Tensor | None,
        parent_indices: torch.Tensor | None,
        group_prefix_sums: torch.Tensor | None,
    ) -> None:
        self._broadcast(
            sequences, scores, valid_mask, parent_history, parent_indices, group_prefix_sums
        )

    def fixed(
        self,
        *,
        final_decode: bool,
        tokens: torch.Tensor,
        parents: torch.Tensor,
        scores: torch.Tensor,
        flat_indices: torch.Tensor,
        execute: torch.Tensor,
        reorder: torch.Tensor,
        next_completed: torch.Tensor,
        error_code: torch.Tensor,
    ) -> None:
        control = (execute, reorder, next_completed, error_code)
        if final_decode:
            # Selection is skipped on this step. Only control rows are live.
            self._broadcast(*control)
        else:
            self._broadcast(tokens, parents, scores, flat_indices, *control)

    def prefill(
        self,
        *,
        sequence: torch.Tensor,
        scores: torch.Tensor,
        error_code: torch.Tensor | None,
    ) -> None:
        self._broadcast(sequence, scores, error_code)

    def dynamic(
        self,
        *,
        tokens: torch.Tensor,
        parents: torch.Tensor,
        scores: torch.Tensor,
        error_code: torch.Tensor | None,
    ) -> None:
        self._broadcast(tokens, parents, scores, error_code)


LOCAL_DECISIONS = DecisionSync(1, None)
