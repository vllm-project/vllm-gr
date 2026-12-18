# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""SID stage vocabularies and compact LM-head projections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import regex as re
import torch
import torch.nn.functional as F

_SID_TOKEN = re.compile(r"<s_([abc])_([0-9]+)>")


@dataclass(frozen=True, slots=True)
class StageVocabulary:
    """Ascending global token IDs and common stage projection width."""

    full_vocab_size: int
    vocab_size: int
    stage_token_ids: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def build_sid_stage_vocab(
    tokenizer: Any, vocab_size: int, device: torch.device | str
) -> StageVocabulary:
    """Build independent SA, SB, SC maps from the model tokenizer."""
    vocabulary = tokenizer.get_vocab()
    if not isinstance(vocabulary, Mapping):
        raise TypeError("tokenizer.get_vocab() must return a mapping")
    stages: dict[str, list[int]] = {family: [] for family in "abc"}
    seen_ids: set[int] = set()
    seen_names: set[tuple[str, int]] = set()
    for token, token_id in vocabulary.items():
        match = _SID_TOKEN.fullmatch(token)
        if match is None:
            continue
        family, number = match.group(1), int(match.group(2))
        if type(token_id) is not int or not 0 <= token_id < vocab_size:
            raise ValueError(f"SID token {token!r} has an invalid token ID")
        if token_id in seen_ids or (family, number) in seen_names:
            raise ValueError(f"duplicate SID token ID or numeric name: {token!r}")
        seen_ids.add(token_id)
        seen_names.add((family, number))
        stages[family].append(token_id)
    if any(not ids for ids in stages.values()):
        raise ValueError("SID stage vocabulary requires all three families")
    maps = tuple(
        torch.tensor(sorted(stages[family]), dtype=torch.int64, device=device) for family in "abc"
    )
    return StageVocabulary(vocab_size, max(map(len, stages.values())), (maps[0], maps[1], maps[2]))


class StageProjection:
    """Own indexed unquantized LM-head rows without patching the native model."""

    @staticmethod
    def supports(model: torch.nn.Module) -> bool:
        """Direct projection must preserve the loaded model's logits implementation."""
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeForCausalLM

        from vllm_gr.ops.sliced_logits import is_supported_unquantized_lm_head

        processor = getattr(model, "logits_processor", None)
        head = getattr(model, "lm_head", None)
        weight = getattr(head, "weight", None)
        compute = getattr(getattr(model, "compute_logits", None), "__func__", None)
        return (
            compute in (Qwen3ForCausalLM.compute_logits, Qwen3MoeForCausalLM.compute_logits)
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
    ) -> None:
        self.vocab_size = stage_vocab.vocab_size
        self.dtype = head_dtype or weight.dtype
        self.scale = scale
        self.soft_cap = soft_cap
        with torch.no_grad():
            self.weights = tuple(
                weight.index_select(0, ids).to(dtype=self.dtype)
                for ids in stage_vocab.stage_token_ids
            )
            self.biases = tuple(
                None if bias is None else bias.index_select(0, ids).to(dtype=self.dtype)
                for ids in stage_vocab.stage_token_ids
            )
        self.device_memory_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (*self.weights, *self.biases)
            if tensor is not None
        )

    @classmethod
    def from_model(cls, model: torch.nn.Module, stage_vocab: StageVocabulary) -> StageProjection:
        head = model.lm_head
        processor = model.logits_processor
        return cls(
            head.weight,
            stage_vocab,
            bias=getattr(head, "bias", None),
            head_dtype=getattr(processor, "head_dtype", None),
            scale=processor.scale,
            soft_cap=processor.soft_cap,
        )

    def compute_logits(self, hidden_states: torch.Tensor, stage_index: int) -> torch.Tensor:
        if stage_index not in (0, 1, 2):
            raise ValueError("projection stage index must be 0, 1, or 2")
        logits = F.linear(
            hidden_states.to(dtype=self.dtype), self.weights[stage_index], self.biases[stage_index]
        )
        if self.soft_cap is not None:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits *= self.scale
        return F.pad(logits, (0, self.vocab_size - logits.shape[-1]), value=-float("inf"))

    def close(self) -> None:
        self.weights = ()
        self.biases = ()
