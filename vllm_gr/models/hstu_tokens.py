# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Validate dense HSTU input IDs before transferring a batch to the device."""

import torch


def validate_hstu_token_ids(
    token_ids: torch.Tensor,
    *,
    vocab_size: int,
    item_vocab_size: int,
    candidate_count: int,
) -> None:
    """Check a CPU batch of [item, action] pairs followed by candidate IDs.

    Every ID must fit the model vocabulary. Only items and candidates index
    the item table. Action IDs below the action offset are clamped to zero
    during feature preparation.
    """
    if (
        not isinstance(token_ids, torch.Tensor)
        or token_ids.device.type != "cpu"
        or token_ids.layout != torch.strided
        or token_ids.is_nested
        or token_ids.dtype not in (torch.int32, torch.int64)
        or token_ids.ndim != 2
        or not token_ids.numel()
    ):
        raise ValueError("HSTU token IDs must be a nonempty 2D CPU int32 or int64 tensor")
    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")
    if type(item_vocab_size) is not int or item_vocab_size <= 0:
        raise ValueError("item_vocab_size must be a positive integer")
    if type(candidate_count) is not int or not 0 < candidate_count <= token_ids.shape[1]:
        raise ValueError("candidate_count must be a positive integer within the prompt width")
    history = token_ids.shape[1] - candidate_count
    if history % 2:
        raise ValueError("HSTU history must contain item and action pairs")

    minimum, maximum = torch.aminmax(token_ids)
    low, high = minimum.item(), maximum.item()
    if low < 0 or high >= vocab_size:
        raise ValueError(f"Token id {low if low < 0 else high} is out of vocabulary")
    if high < item_vocab_size:
        return

    if history:
        item = token_ids[:, :history:2].max().item()
        if item >= item_vocab_size:
            raise ValueError(
                f"History item ID {item} is outside the HSTU item table [0, {item_vocab_size})"
            )
    candidate = token_ids[:, history:].max().item()
    if candidate >= item_vocab_size:
        raise ValueError(
            f"Candidate ID {candidate} is outside the HSTU item table [0, {item_vocab_size})"
        )
