# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Derive structural candidate validity from canonical constraint tables."""

from __future__ import annotations

import torch

from vllm_gr.constraints.table import row_pair_keys


def constraint_candidate_counts(
    sequence_group: torch.Tensor,
    first_token_ids: torch.Tensor,
    prefix1_offsets: torch.Tensor,
    prefix1_pair_keys: torch.Tensor,
    prefix2_value_offsets: torch.Tensor,
    *,
    current_step: int,
    vocab_size: int,
) -> torch.Tensor:
    """Return the legal candidate count for every flattened operator row."""

    rows = sequence_group.reshape(-1, sequence_group.shape[-1])
    row_count = rows.shape[0]
    device = sequence_group.device
    if current_step == 0:
        return torch.full(
            (row_count,),
            first_token_ids.numel(),
            dtype=torch.int64,
            device=device,
        )

    _, counts = constraint_prefix_ranges(
        rows,
        prefix1_offsets,
        prefix1_pair_keys,
        prefix2_value_offsets,
        current_step=current_step,
        vocab_size=vocab_size,
    )
    return counts.to(torch.int64)


def constraint_prefix_ranges(
    rows: torch.Tensor,
    prefix1_offsets: torch.Tensor,
    prefix1_pair_keys: torch.Tensor,
    prefix2_value_offsets: torch.Tensor,
    *,
    current_step: int,
    vocab_size: int,
    trie_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CSR starts and lengths for flattened prefixes, with zero length for invalid rows."""
    first = rows[:, 0].to(torch.int64)
    first_valid = (first >= 0) & (first < vocab_size)
    first = first.clamp(0, max(vocab_size - 1, 0))
    if trie_ids is not None:
        first = first + trie_ids.to(torch.int64) * vocab_size
    if current_step == 1:
        positions = first
        offsets = prefix1_offsets
        valid = first_valid
    else:
        if prefix1_pair_keys.numel() == 0 or prefix2_value_offsets.numel() < 2:
            empty = torch.zeros_like(first)
            return empty, empty
        # Invalid tokens can encode the same key as a valid pair.
        second = rows[:, 1].to(torch.int64)
        valid = first_valid & (second >= 0) & (second < vocab_size)
        queries = row_pair_keys(first, second, vocab_size)
        positions = torch.searchsorted(prefix1_pair_keys, queries)
        positions = positions.clamp_max(prefix1_pair_keys.numel() - 1)
        valid = valid & (prefix1_pair_keys.index_select(0, positions) == queries)
        offsets = prefix2_value_offsets

    begins = offsets.index_select(0, positions)
    counts = offsets.index_select(0, positions + 1) - begins
    return begins, counts.masked_fill(~valid, 0)


def shard_eligibility(
    token_ids: torch.Tensor,
    prefixes: torch.Tensor,
    step: int,
    tables: tuple[torch.Tensor, ...],
    *,
    vocab_size: int,
    max_degree: int,
    trie_ids: torch.Tensor | None = None,
    root_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map legal CSR children to the columns of a sorted, possibly sparse shard."""
    first, offsets, second, pairs, pair_offsets, third = tables
    values = (first, second, third)[step]
    rows, width = prefixes.shape[0], token_ids.numel()
    mask = torch.zeros((rows, width + 1), dtype=torch.bool, device=prefixes.device)
    if width and values.numel():
        if step:
            starts, counts = constraint_prefix_ranges(
                prefixes,
                offsets,
                pairs,
                pair_offsets,
                current_step=step,
                vocab_size=vocab_size,
                trie_ids=trie_ids,
            )
        elif trie_ids is not None:
            if root_offsets is None:
                raise ValueError("multi-Trie selection requires root offsets")
            roots = trie_ids.long()
            starts = root_offsets[roots]
            counts = root_offsets[roots + 1] - starts
        else:
            starts = prefixes.new_zeros(rows)
            counts = starts + first.numel()
        # The sentinel column absorbs missing children and out-of-shard IDs.
        # Bound temporary indices even for high-degree catalogs.
        for start in range(0, max_degree, 4096):
            pos = torch.arange(start, min(start + 4096, max_degree), device=prefixes.device)
            indices = (starts[:, None] + pos).clamp_max(values.numel() - 1)
            children = values[indices].long()
            columns = torch.searchsorted(token_ids, children)
            matches = token_ids[columns.clamp_max(width - 1)] == children
            mask.scatter_(1, columns.masked_fill(~matches | (pos >= counts[:, None]), width), True)
    return mask[:, :width]


def valid_mask_from_counts(counts: torch.Tensor, top_k: int) -> torch.Tensor:
    """Expand per-row counts into the fixed-width valid-prefix mask."""

    if counts.dim() != 1:
        raise ValueError(f"candidate counts must be 1-D, got shape {tuple(counts.shape)}")
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    positions = torch.arange(top_k, dtype=torch.int64, device=counts.device)
    return positions.unsqueeze(0).lt(counts.clamp(min=0, max=top_k).unsqueeze(1)).contiguous()


__all__ = ["constraint_candidate_counts", "constraint_prefix_ranges", "valid_mask_from_counts"]
