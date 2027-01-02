# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Opt-in FP32 Qwen3.5 Dense head with a single catalog-wide scoring domain."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from vllm_gr.constraints.backend import ConstraintMetadata, ConstraintOutput
from vllm_gr.constraints.scoring import score_selected_tokens

from .config import is_qwen35_hybrid

if TYPE_CHECKING:
    from ..candidates import AscendConstraintBackend


def center_window(logits: torch.Tensor) -> torch.Tensor:
    """Center each full row before temperature scaling to avoid FP32 cancellation."""
    peak = logits.amax(dim=1, keepdim=True)
    # Leave non-finite rows to the shared scorer, including all -inf windows.
    return logits - torch.where(torch.isfinite(peak), peak, 0.0)


def use_fp32_head(config: Any) -> bool:
    """Keep the native Ascend scoring policy unless the Dense head requests FP32."""
    # Native vLLM narrows model_config.head_dtype to the platform's supported
    # model dtypes. The Beam head requests an accumulator output, not FP32 weights.
    model = getattr(config, "model_config", None)
    requested = getattr(getattr(model, "hf_config", None), "head_dtype", None)
    return requested in ("float32", torch.float32) and is_qwen35_hybrid(config)


class Qwen35WindowProjection:
    """Bind the loaded head and the leased table version for one Beam request."""

    def __init__(
        self,
        model: Any,
        vocab_size: int,
        backend: AscendConstraintBackend | None,
    ) -> None:
        from vllm_gr.ops.sliced_logits import is_supported_unquantized_lm_head

        processor = model.logits_processor
        head = model.lm_head
        if (
            not is_supported_unquantized_lm_head(head)
            or processor.logits_as_input
            or head.weight.dtype != torch.bfloat16
            or head.weight.ndim != 2
            or head.weight.shape[0] < vocab_size
        ):
            raise ValueError("Qwen3.5 FP32 output requires the unquantized BF16 LM head")
        if backend is not None and backend.info.table_metadata.vocab_size != vocab_size:
            raise ValueError("Qwen3.5 table and model vocabulary sizes must agree")
        self.backend = backend
        self.start, size = backend.token_window if backend is not None else (0, vocab_size)
        self.end = self.start + size
        if not 0 <= self.start < self.end <= vocab_size:
            raise ValueError("Invalid Qwen3.5 projection window")
        # These are views of the live tied embedding, never a copy of the FP32 vocabulary.
        self.weight = head.weight[self.start : self.end]
        bias = getattr(head, "bias", None)
        self.bias = None if bias is None else bias[self.start : self.end]
        self.soft_cap = processor.soft_cap
        self.scale = processor.scale

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Preserve FP32 accumulator output before any selection or normalization."""
        if hidden_states.device.type == "npu":
            logits = torch.mm(hidden_states, self.weight.t(), out_dtype=torch.float32)
        else:
            # CPU reference for the Ascend host suite.
            logits = F.linear(hidden_states.float(), self.weight.float())
        if self.bias is not None:
            logits.add_(self.bias)
        if self.soft_cap is not None:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits.mul_(self.scale)
        return logits

    def select_for_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, trie_ids: tuple[int, ...]
    ) -> ConstraintOutput:
        """Use the catalog only for legality and normalize over all projected logits."""
        backend = self.backend
        if backend is None:
            raise RuntimeError("Constrained selection needs a bound table")
        if logits.dtype != torch.float32 or logits.shape[1] != self.end - self.start:
            raise ValueError("Expected the complete FP32 Qwen3.5 projection window")
        vocab = backend.stage_vocab
        if vocab is not None:
            ids = vocab.stage_token_ids[metadata.current_step]
            local = logits.index_select(1, ids - self.start)
            ranked = F.pad(local, (0, vocab.vocab_size - ids.numel()), value=-float("inf"))
            del local
        else:
            # The native selector expects global IDs when alignment prevents compaction.
            tail = backend.info.table_metadata.vocab_size - self.end
            ranked = (
                F.pad(logits, (self.start, tail), value=-float("inf"))
                if self.start or tail
                else logits
            )
        selected = backend.select_for_rows(ranked, metadata, trie_ids)
        del ranked
        # Replacing the row-wise constant preserves each parent's local Top-K. Do this
        # before the cross-parent merge, where those constants affect global ranking.
        scores = score_selected_tokens(
            center_window(logits),
            selected.token_ids,
            selected.valid_mask,
            metadata.temperatures,
            vocab_offset=self.start,
        )
        return ConstraintOutput(selected.token_ids, scores, selected.valid_mask)
