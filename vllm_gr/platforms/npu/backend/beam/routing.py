# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Group compact Trie lookups and restore physical row order on Ascend."""

from collections.abc import Callable
from dataclasses import replace
from itertools import groupby

import torch

from vllm_gr.constraints.backend import ConstraintMetadata, ConstraintOutput


def select_compact_rows(
    logits: torch.Tensor,
    metadata: ConstraintMetadata,
    trie_ids: tuple[int, ...],
    select_rows: Callable[[torch.Tensor, ConstraintMetadata, tuple[int, ...]], ConstraintOutput],
) -> ConstraintOutput:
    """Select each Trie once and return results in physical row order."""
    runs = [root for root, _ in groupby(trie_ids)]
    if len(runs) <= 2 or len(set(runs)) == len(runs):
        return select_rows(logits, metadata, trie_ids)

    order = sorted(range(len(trie_ids)), key=trie_ids.__getitem__)
    inverse = [0] * len(order)
    for grouped_row, original_row in enumerate(order):
        inverse[original_row] = grouped_row
    indices, restore = torch.tensor([order, inverse], dtype=torch.int64, device=logits.device)
    temps = metadata.temperatures
    grouped = replace(
        metadata,
        prefix_token_ids=metadata.prefix_token_ids.index_select(0, indices),
        temperatures=temps if temps.numel() == 1 else temps.index_select(0, indices),
    )
    output = select_rows(
        logits.index_select(0, indices), grouped, tuple(trie_ids[row] for row in order)
    )
    return ConstraintOutput(
        output.token_ids.index_select(0, restore),
        output.logprobs.index_select(0, restore),
        output.valid_mask.index_select(0, restore),
    )
