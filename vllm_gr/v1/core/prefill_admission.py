# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam Prefill decisions without queue, session or block pool mutations."""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_gr.v1.core.prefill_planner import PrefillBatch, PrefillPlan
    from vllm_gr.v1.core.user_kv_cache import UserKVSelection


class PrefillDecision(Enum):
    ADMIT = auto()
    WAIT = auto()
    NEED_BLOCKS = auto()
    RETRY_COLD = auto()
    REJECT_BUDGET = auto()
    REJECT_CAPACITY = auto()
    REJECT_RETRY = auto()


def decide_prefill(
    batch: PrefillBatch,
    *,
    token_budget: int,
    usable_blocks: int,
    free_blocks: int,
    watermark: int,
    running: int,
    waiting: int,
    max_active: int,
) -> PrefillDecision:
    """Check permanent limits before considering temporary resource pressure.

    The first request in an empty scheduler can use the watermark. A multi-request
    batch must leave it for the remaining members even when starting from idle.
    """
    if batch.query_tokens > token_budget:
        return PrefillDecision.REJECT_BUDGET
    static_reserve = watermark if len(batch.plans) > 1 else 0
    if batch.total_blocks + static_reserve > usable_blocks:
        return PrefillDecision.REJECT_CAPACITY
    if running + waiting > max_active:
        return PrefillDecision.WAIT
    # Requests that are already running do not need a new admission.
    reserve = 0
    if waiting:
        reserve = watermark if running else static_reserve
    if batch.required_free_blocks + reserve > free_blocks:
        return PrefillDecision.NEED_BLOCKS
    return PrefillDecision.ADMIT


def decide_oversized_hit(
    cold: PrefillPlan | None, *, token_budget: int, usable_blocks: int
) -> PrefillDecision:
    """Check the cold extent before the cache inspects ownership of the hit."""
    if cold is not None and cold.query_tokens <= token_budget and cold.new_blocks <= usable_blocks:
        return PrefillDecision.RETRY_COLD
    return PrefillDecision.REJECT_CAPACITY


def decide_block_shortage(selection: UserKVSelection, *, retried: bool) -> PrefillDecision:
    """After idle eviction or native allocation fails, retry at most once.

    Reclaiming a fully used hit cannot relieve temporary pressure. A partial
    hit can release the unused tail of a longer history.
    """
    if retried:
        return PrefillDecision.REJECT_RETRY
    if selection.source is None or selection.computed_tokens >= selection.source.tokens:
        return PrefillDecision.WAIT
    return PrefillDecision.RETRY_COLD
