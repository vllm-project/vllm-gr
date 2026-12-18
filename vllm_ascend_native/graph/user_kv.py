# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Inputs and shape compatibility for managed Prefill replay."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AscendUserKVPrefill:
    cached_tokens: int
    prompt_tokens: int
    repeat: bool


@dataclass(frozen=True, slots=True)
class AscendUserKVPrefillBatch:
    request_ids: tuple[str, ...]
    rows: tuple[AscendUserKVPrefill, ...]
    kv_blocks: tuple[tuple[int, ...], ...]


def supports_repeat_source(
    groups: Mapping[tuple[int, int], int], prompt_length: int, query: int, source_length: int
) -> bool:
    """Check source compatibility for an already qualified target shape."""
    if source_length == prompt_length:
        return True
    prefix = prompt_length - query
    group = groups.get((prompt_length, query))
    return group is not None and group == groups.get((source_length, source_length - prefix))
