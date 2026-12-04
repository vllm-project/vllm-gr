# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Bound wide Catalog Beam logits memory with streamed vocabulary projection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from vllm_gr.constraints.backend import ConstraintOutput
from vllm_gr.constraints.scoring import INVALID_LOGIT

if TYPE_CHECKING:
    from .model_runner import MLUGRModelRunner

# Budget for one wave's BF16 GEMM output and its FP32 values. A small wave
# may use one native projection, while a larger wave slices the vocabulary.
VOCAB_TILE_ELEMENTS = 8 * 1024**2
_VOCAB_TILE_ALIGNMENT = 256


@dataclass(frozen=True, slots=True)
class CompactBeamScores:
    candidates: ConstraintOutput
    invalid_rows: torch.Tensor


def eligible_streaming_head(runner: MLUGRModelRunner) -> torch.Tensor | None:
    """Use the untied or tied native Qwen3 weight when simple BF16 GEMM is valid."""
    from vllm import envs
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    parallel = runner.parallel_config
    if (
        envs.VLLM_BATCH_INVARIANT
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or runner.model_config.quantization is not None
        or getattr(runner, "lora_config", None) is not None
        or runner.model_config.hf_config.model_type != "qwen3"
    ):
        return None
    model = runner.model
    head = getattr(model, "lm_head", None)
    processor = getattr(model, "logits_processor", None)
    if (
        getattr(getattr(model, "compute_logits", None), "__func__", None)
        is not Qwen3ForCausalLM.compute_logits
        or not isinstance(head, VocabParallelEmbedding)
        or type(head.quant_method) is not UnquantizedEmbeddingMethod
        or type(processor) is not LogitsProcessor
        or processor.logits_as_input
        or processor.soft_cap is not None
        or processor.scale != 1.0
        or processor.org_vocab_size != runner.vocab_size
        or getattr(processor, "_gr_vocab_slice", None) is not None
        or getattr(head, "bias", None) is not None
    ):
        return None
    weight = head.weight
    if (
        weight.device.type != "mlu"
        or weight.dtype != torch.bfloat16
        or processor.head_dtype not in (None, weight.dtype)
        or weight.ndim != 2
        or not weight.is_contiguous()
        or weight.shape[0] < runner.vocab_size
    ):
        return None
    return weight[: runner.vocab_size]


class MLUConstrainedProjection:
    """Keep compact results across the native scorer's separate Decode waves."""

    def __init__(
        self,
        weight: torch.Tensor,
        candidate_ids: torch.Tensor,
        candidate_mask: torch.Tensor,
        *,
        width: int,
        top_k: int,
        tile_columns: int | None = None,
    ) -> None:
        self._weight = weight
        self._ids = candidate_ids
        self._mask = candidate_mask
        self._width = width
        self._top_k = top_k
        self._tile_columns = tile_columns
        shape = (candidate_ids.shape[0], top_k)
        self._tokens = torch.zeros(shape, dtype=torch.int32, device=weight.device)
        self._logprobs = torch.full(shape, INVALID_LOGIT, dtype=torch.float32, device=weight.device)
        self._valid = torch.zeros(shape, dtype=torch.bool, device=weight.device)
        self._invalid_rows = torch.zeros(shape[0], dtype=torch.bool, device=weight.device)
        self.projected_rows = 0
        self.max_tile_columns = 0

    def store(self, hidden: torch.Tensor, groups: tuple[tuple[int, int, int], ...]) -> None:
        """Score one native-wave geometry and copy its results into batch row order."""
        spans = tuple(
            slice(item * self._width + start, item * self._width + stop)
            for item, start, stop in groups
        )
        if len(spans) == 1:
            ids, mask = self._ids[spans[0]], self._mask[spans[0]]
        else:
            ids = torch.cat([self._ids[span] for span in spans])
            mask = torch.cat([self._mask[span] for span in spans])
        # Preserve the native GEMM's M dimension. Combining waves into a
        # taller GEMM can change BF16 rounding even with identical hidden rows.
        scores = self._score(hidden, ids, mask)
        offset = 0
        for span in spans:
            count = span.stop - span.start
            source = slice(offset, offset + count)
            self._tokens[span].copy_(scores.candidates.token_ids[source])
            self._logprobs[span].copy_(scores.candidates.logprobs[source])
            self._valid[span].copy_(scores.candidates.valid_mask[source])
            self._invalid_rows[span].copy_(scores.invalid_rows[source])
            offset += count
        self.projected_rows += offset

    def output(self) -> CompactBeamScores:
        return CompactBeamScores(
            ConstraintOutput(self._tokens, self._logprobs, self._valid), self._invalid_rows
        )

    def _score(
        self, hidden: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor
    ) -> CompactBeamScores:
        weight = self._weight
        vocab_size = weight.shape[0]
        columns = self._tile_columns
        if columns is None:
            columns = VOCAB_TILE_ELEMENTS // hidden.shape[0]
            if columns < vocab_size:
                columns = max(
                    _VOCAB_TILE_ALIGNMENT, columns // _VOCAB_TILE_ALIGNMENT * _VOCAB_TILE_ALIGNMENT
                )
        self.max_tile_columns = max(self.max_tile_columns, min(columns, vocab_size))
        if columns >= vocab_size:
            logits = F.linear(hidden, weight).float()
            normalizer = logits.logsumexp(dim=1, keepdim=True)
            selected = logits.gather(1, ids)
        else:
            selected = torch.zeros_like(ids, dtype=torch.float32)
            normalizer = torch.full(
                (hidden.shape[0], 1), -torch.inf, dtype=torch.float32, device=hidden.device
            )
            for start in range(0, vocab_size, columns):
                tile = F.linear(hidden, weight[start : start + columns]).float()
                normalizer = torch.logaddexp(normalizer, tile.logsumexp(dim=1, keepdim=True))
                local = ids - start
                in_tile = mask & (local >= 0) & (local < tile.shape[1])
                gathered = tile.gather(1, local.clamp(0, tile.shape[1] - 1))
                selected = torch.where(in_tile, gathered, selected)

        # Temperature zero/one leaves logits unscaled, so NaN/+Inf in the
        # full-window reduction identify exactly the same poisoned rows as the
        # native Beam path, even when a row has no legal candidates.
        invalid_rows = (normalizer.isnan() | normalizer.isposinf()).flatten()
        normalizer.masked_fill_(normalizer.isneginf(), 0)
        normalizer.masked_fill_(normalizer.isposinf(), float("nan"))

        # Canonical buckets order equal scores by token ID. This includes legal
        # negative infinity preceding padding.
        sort_scores = selected.masked_fill(~mask | selected.isnan(), -torch.inf)
        order = sort_scores.argsort(dim=1, descending=True, stable=True)[:, : self._top_k]
        valid = mask.gather(1, order)
        token_ids = ids.gather(1, order).masked_fill(~valid, 0)
        logprobs = selected.gather(1, order) - normalizer
        logprobs.masked_fill_(~valid, INVALID_LOGIT)
        return CompactBeamScores(ConstraintOutput(token_ids, logprobs, valid), invalid_rows)
