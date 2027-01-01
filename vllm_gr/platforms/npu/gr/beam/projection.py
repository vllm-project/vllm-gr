# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""SID stage vocabularies and compact LM-head projections."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vllm_gr.v1.beam.parallel import BeamVocabShard


@dataclass(frozen=True, slots=True)
class StageVocabulary:
    """Ascending global token IDs and common stage projection width."""

    full_vocab_size: int
    vocab_size: int
    stage_token_ids: tuple[torch.Tensor, ...]

    @classmethod
    def from_token_ids(
        cls,
        stages: tuple[list[int], ...],
        vocab_size: int,
        device: torch.device | str,
        *,
        full_logits_width: int | None = None,
    ) -> StageVocabulary:
        if full_logits_width is None:
            full_logits_width = vocab_size
        elif full_logits_width < vocab_size:
            raise ValueError("full logits must cover the SID token ID range")
        if len(stages) != 3 or not all(stages):
            raise ValueError("SID requires three nonempty token ID groups")
        seen: set[int] = set()
        for ids in stages:
            previous = -1
            for token_id in ids:
                if type(token_id) is not int or not 0 <= token_id < vocab_size:
                    raise ValueError(
                        f"invalid SID token ID {token_id!r} for vocabulary size {vocab_size}"
                    )
                if token_id <= previous or token_id in seen:
                    raise ValueError(
                        "SID token IDs must be globally unique and ascending in each group"
                    )
                seen.add(token_id)
                previous = token_id
        token_ids = tuple(torch.tensor(ids, dtype=torch.int64, device=device) for ids in stages)
        return cls(full_logits_width, max(map(len, stages)), token_ids)


class StageProjection:
    """Own indexed unquantized LM-head rows without patching the native model."""

    @staticmethod
    def supports(model: torch.nn.Module) -> bool:
        """Direct projection must preserve the loaded model's logits implementation."""
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        from vllm_gr.models import projection_capabilities
        from vllm_gr.ops.sliced_logits import is_supported_unquantized_lm_head

        processor = getattr(model, "logits_processor", None)
        head = getattr(model, "lm_head", None)
        weight = getattr(head, "weight", None)
        return (
            projection_capabilities(model).indexed_stage
            and type(processor) is LogitsProcessor
            and not processor.logits_as_input
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.is_floating_point()
            and is_supported_unquantized_lm_head(head)
        )

    def __init__(
        self,
        weight: torch.Tensor,
        stage_vocab: StageVocabulary,
        *,
        bias: torch.Tensor | None = None,
        head_dtype: torch.dtype | None = None,
        scale: float = 1.0,
        soft_cap: float | None = None,
        shard: BeamVocabShard | None = None,
    ) -> None:
        self.vocab_size = stage_vocab.vocab_size
        self.token_ids = stage_vocab.stage_token_ids
        offset = 0
        if shard is not None:
            offset = shard.start
            self.token_ids = tuple(shard.sparse(ids) for ids in self.token_ids)
        self.sharded = shard is not None
        self.dtype = head_dtype or weight.dtype
        self.scale = scale
        self.soft_cap = soft_cap
        with torch.no_grad():
            self.weights = tuple(
                weight.index_select(0, ids - offset).to(dtype=self.dtype) for ids in self.token_ids
            )
            self.biases = tuple(
                None if bias is None else bias.index_select(0, ids - offset).to(dtype=self.dtype)
                for ids in self.token_ids
            )

    @classmethod
    def from_model(cls, model: torch.nn.Module, stage_vocab: StageVocabulary) -> StageProjection:
        head = model.lm_head
        processor = model.logits_processor
        shard = None
        if getattr(head, "tp_size", 1) > 1:
            from vllm_gr.ops.sliced_logits import get_rank_vocab_bounds

            start, end = get_rank_vocab_bounds(head)
            shard = BeamVocabShard(start, end, head.weight.device)
        return cls(
            head.weight,
            stage_vocab,
            bias=getattr(head, "bias", None),
            head_dtype=getattr(processor, "head_dtype", None),
            scale=processor.scale,
            soft_cap=processor.soft_cap,
            shard=shard,
        )

    def compute_logits(self, hidden_states: torch.Tensor, stage_index: int) -> torch.Tensor:
        if stage_index not in (0, 1, 2):
            raise ValueError("projection stage index must be 0, 1, or 2")
        if self.weights[stage_index].shape[0] == 0:
            return hidden_states.new_empty((hidden_states.shape[0], 0), dtype=self.dtype)
        logits = F.linear(
            hidden_states.to(dtype=self.dtype), self.weights[stage_index], self.biases[stage_index]
        )
        if self.soft_cap is not None:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits *= self.scale
        if self.sharded:
            return logits
        return F.pad(logits, (0, self.vocab_size - logits.shape[-1]), value=-float("inf"))

    def close(self) -> None:
        self.weights = ()
        self.biases = ()
        self.token_ids = ()
