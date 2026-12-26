# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Catalog-free CUDA Beam projection onto one contiguous SID family."""

from typing import Any

import torch
from torch.nn.functional import linear

from vllm_gr.v1.beam.sid_stage_vocab import (
    sid_stage_token_ids,
    validate_sid_stage_masks,
)


def validate_sid_stage_head(worker: Any) -> int:
    from vllm_gr.v1.worker.cuda.head_projection import eligible_head

    projection = eligible_head(worker)
    if (
        projection is None
        or projection[0].dtype != torch.bfloat16
        or worker.parallel_config.data_parallel_size != 1
    ):
        raise ValueError(
            "gr.sid_stage_vocab requires a single CUDA GPU and a native unquantized BF16 Qwen3 head"
        )
    _, processor = projection
    return int(processor.org_vocab_size)


def resolve_sid_stage_ranges(
    tokenizer: Any,
    vocab_size: int,
    ranges: tuple[tuple[int, int], ...] | None,
    *,
    masked_token_ids: list[int] | None = None,
) -> tuple[tuple[int, int], ...]:
    if ranges is None:
        inferred: list[tuple[int, int]] = []
        for stage, ids in enumerate(sid_stage_token_ids(tokenizer, vocab_size), start=1):
            start, end = ids[0], ids[-1] + 1
            if end - start != len(ids):
                raise ValueError(
                    f"CUDA gr.sid_stage_vocab requires contiguous token IDs for stage {stage}"
                )
            inferred.append((start, end))
        ranges = tuple(inferred)
    elif any(end > vocab_size for _, end in ranges):
        raise ValueError("gr.sid_stage_ranges exceeds the model's output vocabulary")

    validate_sid_stage_masks((range(start, end) for start, end in ranges), masked_token_ids)
    return ranges


def project_sid_stage(
    hidden: torch.Tensor, weight: torch.Tensor, token_range: tuple[int, int]
) -> torch.Tensor:
    start, end = token_range
    return linear(hidden, weight[start:end])


def restore_sid_token_ids(ids: torch.Tensor, valid: torch.Tensor, start: int) -> None:
    ids.add_(start).masked_fill_(~valid, 0)
