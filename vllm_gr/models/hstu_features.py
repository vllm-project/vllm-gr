# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Prepare token-derived features for dense HSTU ranking batches."""

from collections.abc import Sequence
from typing import TypedDict

import torch


class UniformHSTUFeatures(TypedDict):
    """Tensor fields shared by all requests in a uniform ranking batch.

    Items, categories and actions have shape [batch, history + targets].
    Timestamps and packing indices include the leading context token.
    Candidate IDs retain the input dtype and request order.
    """

    item_ids: torch.Tensor
    category_ids: torch.Tensor
    actions: torch.Tensor
    timestamps: torch.Tensor
    candidate_ids: torch.Tensor
    lengths: torch.Tensor
    model_lengths: torch.Tensor
    target_counts: torch.Tensor
    token_index: torch.Tensor
    candidate_index: torch.Tensor


def try_prepare_uniform_hstu_features(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: Sequence[int],
    candidate_num: Sequence[int],
    *,
    item_vocab_size: int,
    category_vocab_size: int,
    context_timestamps: torch.Tensor,
) -> UniformHSTUFeatures | None:
    """Fold flat [item, action] pairs and candidate tails in one batch.

    Return None for layouts that need the general per-request path. Offsets
    and target counts are host metadata. Ignore any unused capacity after
    the last offset. The caller owns ID validation and user features.
    """
    batch = len(candidate_num)
    if not batch or len(query_start_loc) != batch + 1:
        return None
    targets = candidate_num[0]
    width = query_start_loc[1]
    if (
        type(targets) is not int
        or targets <= 0
        or type(width) is not int
        or width < targets
        or (width - targets) % 2
        or any(type(k) is not int or k != targets for k in candidate_num)
        or any(type(x) is not int or x != i * width for i, x in enumerate(query_start_loc))
    ):
        return None
    total = batch * width
    if (
        input_ids.ndim != 1
        or positions.ndim != 1
        or input_ids.numel() < total
        or positions.numel() < total
        or input_ids.device != positions.device
        or input_ids.dtype not in (torch.int32, torch.int64)
        or positions.dtype not in (torch.int32, torch.int64)
        or context_timestamps.shape != (1,)
    ):
        return None

    device = input_ids.device
    history_tokens = width - targets
    history = history_tokens // 2
    length = history + targets
    rows = input_ids[:total].reshape(batch, width)
    candidates = rows[:, history_tokens:]
    items = torch.cat((rows[:, :history_tokens:2], candidates), dim=1).long()
    actions = items.new_zeros((batch, length))
    timestamps = items.new_zeros((batch, length + 1))
    timestamps[:, :1] = context_timestamps.to(device=device)
    if history:
        actions[:, :history] = (rows[:, 1:history_tokens:2] - item_vocab_size).clamp_min(0)
        times = positions[:total].reshape(batch, width)[:, :history_tokens:2]
        timestamps[:, 1 : history + 1] = times
        # Every target uses its own request's last item time. With no history
        # the query time stays zero, even for a nonzero context timestamp.
        timestamps[:, history + 1 :] = times[:, -1:]

    # No row padding survives folding. The packed token index is the identity
    # and each candidate range is a suffix of its context-inclusive row.
    token_index = torch.arange(batch * (length + 1), device=device, dtype=torch.long)
    candidate_index = token_index.view(batch, -1)[:, -targets:].reshape(-1)
    lengths = torch.full((batch,), length, device=device, dtype=torch.int32)
    return UniformHSTUFeatures(
        item_ids=items,
        category_ids=items % category_vocab_size,
        actions=actions,
        timestamps=timestamps,
        candidate_ids=candidates.clone(memory_format=torch.contiguous_format).view(-1),
        lengths=lengths,
        model_lengths=lengths + 1,
        target_counts=torch.full_like(lengths, targets),
        token_index=token_index,
        candidate_index=candidate_index,
    )
