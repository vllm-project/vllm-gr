# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Unpadded vocabulary layout and native local LM-head projection."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from vllm_gr.models import projection_capabilities


class BeamVocabShard:
    """Map rank-local columns to ascending global token IDs."""

    def __init__(self, start: int, end: int, device: torch.device | str) -> None:
        self.start = start
        self.end = end
        self.token_ids = torch.arange(start, end, device=device)

    def sparse(self, ids: torch.Tensor) -> torch.Tensor:
        return ids[(ids >= self.start) & (ids < self.end)]

    def window(
        self, logits: torch.Tensor, offset: int, size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Intersect a shared catalog window with this rank, including empty overlaps."""
        left = max(offset - self.start, 0)
        right = max(offset + size - self.start, 0)
        return logits[:, left:right], self.token_ids[left:right]


class LocalProjection:
    """Bind the verified native projection once, before graph capture."""

    @classmethod
    def for_runner(cls, runner: Any) -> LocalProjection | None:
        parallel = getattr(getattr(runner, "vllm_config", None), "parallel_config", None)
        tp = getattr(parallel, "tensor_parallel_size", 1)
        if tp == 1:
            return None
        from vllm.distributed import get_tp_group

        group = get_tp_group()
        if group.world_size != tp:
            raise ValueError("Beam TP group does not match the configured size")
        return cls(runner.get_model(), group, runner.vllm_config.model_config.get_vocab_size())

    def __init__(self, model: Any, group: Any, vocab_size: int) -> None:
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        capabilities = projection_capabilities(model)
        if (
            not capabilities.indexed_stage
            or type(model.logits_processor) is not LogitsProcessor
            or model.logits_processor.logits_as_input
            or model.lm_head.tp_size != group.world_size
            or model.lm_head.tp_rank != group.rank_in_group
            or model.lm_head.num_added_embeddings
        ):
            raise ValueError(
                "Beam TP requires a native sharded Qwen3 or Qwen3 MoE head without added tokens"
            )
        head = model.lm_head
        if vocab_size > model.logits_processor.org_vocab_size or vocab_size > head.org_vocab_size:
            raise ValueError("Beam vocabulary exceeds the output head")
        indices = head.shard_indices
        self.shard = BeamVocabShard(
            min(indices.org_vocab_start_index, vocab_size),
            min(indices.org_vocab_end_index, vocab_size),
            head.weight.device,
        )
        self.group = group
        self._project: Callable[[torch.Tensor], torch.Tensor]
        if capabilities.direct_head:
            from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

            local = getattr(model, "compute_logits_local", None)
            if (
                local is None
                or getattr(local, "__func__", None) is not Qwen3ForCausalLM.compute_logits_local
            ):
                raise ValueError("Beam TP requires native Qwen3 compute_logits_local")
            self._project = local
        else:
            # Qwen3 MoE in vLLM 0.36 only provides the full compute_logits.
            self._project = lambda hidden: model.logits_processor(head, hidden, skip_gather=True)

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        return self._project(hidden)[:, : self.shard.end - self.shard.start]
