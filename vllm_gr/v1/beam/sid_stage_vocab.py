# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve catalog-free SID token families independently of the device."""

from collections.abc import Iterable, Mapping
from typing import Any

import regex as re

_SID_TOKEN = re.compile(r"<s_([abc])_([0-9]+)>")


def resolve_sid_stages(
    tokenizer: Any,
    vocab_size: int,
    ranges: tuple[tuple[int, int], ...] | None = None,
    *,
    masked_token_ids: list[int] | None = None,
) -> tuple[range | tuple[int, ...], ...]:
    """Resolve and validate global IDs against the model's logical vocabulary."""
    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError("SID stage vocabulary requires a positive model vocab_size")
    stages: tuple[range | tuple[int, ...], ...]
    if ranges is None:
        stages = _infer_sid_stages(tokenizer, vocab_size)
    else:
        if any(not 0 <= start < end <= vocab_size for start, end in ranges):
            raise ValueError("gr.sid_stage_ranges exceeds the model's logical output vocabulary")
        stages = tuple(range(start, end) for start, end in ranges)
    _validate_sid_stage_masks(stages, masked_token_ids)
    return stages


def _infer_sid_stages(tokenizer: Any, vocab_size: int) -> tuple[tuple[int, ...], ...]:
    if not callable(getattr(tokenizer, "get_vocab", None)):
        raise TypeError("SID stage vocabulary requires tokenizer.get_vocab()")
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
    return tuple(tuple(sorted(ids)) for ids in stages.values())


def _validate_sid_stage_masks(
    stages: Iterable[Iterable[int]], masked_token_ids: list[int] | None
) -> None:
    """Reject a model mask that overlaps any resolved SID stage."""
    if not masked_token_ids:
        return
    masked = set(masked_token_ids)
    for stage, ids in enumerate(stages, start=1):
        overlap = masked.intersection(ids)
        if overlap:
            raise ValueError(
                f"Model masked_token_ids overlap SID token IDs {sorted(overlap)} in stage {stage}"
            )
