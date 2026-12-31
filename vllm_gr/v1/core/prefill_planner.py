# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Plan the native KV extent and history pins for one Beam Prefill attempt."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks

from vllm_gr.v1.core import native_kv_adapter

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.request import Request

    from vllm_gr.v1.core.user_kv_cache import (
        HistoryLayout,
        UserKVCache,
        UserKVSessionState,
        _History,
    )


@dataclass(frozen=True, slots=True)
class PrefillPlan:
    """Snapshot one attempt. Block identities are fixed, their refcounts remain live."""

    request_id: str
    prompt_tokens: int
    lookahead: int
    computed_tokens: int
    native_blocks: int
    held_ids: tuple[int, ...] = ()
    hit: KVCacheBlocks | None = None
    source: _History | None = None
    epoch: int | None = None
    checkpoint_tokens: int = 0
    checkpoint_groups: tuple[int, ...] = ()
    # A repeated populate still runs full Prefill. Its saved history is never a hit.
    retained: _History | None = None

    @property
    def query_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.computed_tokens)

    @property
    def extent(self) -> int:
        return self.prompt_tokens + self.lookahead

    @property
    def new_blocks(self) -> int:
        # Native estimation includes copy-on-write, but excludes detached checkpoints.
        return self.native_blocks + len(self.checkpoint_groups)


class PrefillBatch:
    """Count shared pages once across requests, separately from new allocations."""

    def __init__(self, plans: Iterable[PrefillPlan]) -> None:
        self.plans: dict[str, PrefillPlan] = {}
        self.query_tokens = 0
        self.new_blocks = 0
        pins: dict[int, KVCacheBlock] = {}
        held: set[int] = set()
        for plan in plans:
            self.plans[plan.request_id] = plan
            self.query_tokens += plan.query_tokens
            self.new_blocks += plan.new_blocks
            held.update(plan.held_ids)
            if plan.retained is not None:
                pins.update((block.block_id, block) for block in plan.retained.blocks)
            if plan.hit is not None:
                for group in plan.hit.blocks:
                    pins.update((block.block_id, block) for block in group if not block.is_null)
        self.pins = tuple(pins.values())
        self.total_blocks = self.new_blocks + len(held | pins.keys())

    @property
    def required_free_blocks(self) -> int:
        # Evicting an idle history can move a hit back to the free queue.
        return self.new_blocks + sum(block.ref_cnt == 0 for block in self.pins)


@dataclass(frozen=True, slots=True)
class PrefillPlanner:
    manager: KVCacheManager
    block_size: int
    hybrid: bool

    def plan(
        self,
        request_id: str,
        prompt_tokens: int,
        lookahead: int,
        *,
        computed_tokens: int = 0,
        hit: KVCacheBlocks | None = None,
        held: bool = False,
        history: UserKVSessionState | None = None,
        checkpoint_tokens: int = 0,
        checkpoint_groups: tuple[int, ...] = (),
    ) -> PrefillPlan:
        """Estimate a cold, cached or already allocated request without acquiring pins."""
        held_ids: tuple[int, ...] = ()
        if self.hybrid:
            if held:
                held_ids = tuple(
                    block.block_id
                    for group in self.manager.get_blocks(request_id).blocks
                    for block in group
                    if not block.is_null
                )
            native_blocks = native_kv_adapter.get_num_hybrid_blocks_to_allocate(
                self.manager,
                request_id,
                prompt_tokens,
                computed_tokens,
                lookahead=lookahead,
                computed_blocks=hit.blocks if hit is not None else None,
            )
        else:
            pages = cdiv(prompt_tokens + lookahead, self.block_size)
            if held:
                blocks = self.manager.get_blocks(request_id).blocks[0]
                held_ids = tuple(block.block_id for block in blocks[:pages] if not block.is_null)
            native_blocks = pages - (len(held_ids) if held else computed_tokens // self.block_size)
        return PrefillPlan(
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            lookahead=lookahead,
            computed_tokens=computed_tokens,
            native_blocks=native_blocks,
            held_ids=held_ids,
            hit=hit,
            source=history.source if history is not None else None,
            epoch=history.epoch if history is not None else None,
            checkpoint_tokens=checkpoint_tokens,
            checkpoint_groups=checkpoint_groups,
        )

    def for_request(
        self,
        request: Request,
        lookahead: int,
        *,
        held: bool,
        cache: UserKVCache | None,
        history: UserKVSessionState | None,
    ) -> PrefillPlan:
        """Use the directory only for the first allocation of a managed request."""
        request_id = request.request_id
        prompt_tokens = request.num_prompt_tokens
        if held:
            return self.plan(
                request_id,
                prompt_tokens,
                lookahead,
                computed_tokens=request.num_computed_tokens,
                held=True,
            )
        if history is not None:
            assert cache is not None
            cache.plan_prefill(history, prompt_tokens)
            hit, computed, _ = cache.computed_blocks(history)
            plan = self.plan(
                request_id,
                prompt_tokens,
                lookahead,
                computed_tokens=computed,
                hit=hit,
                history=history,
                checkpoint_tokens=history.saved_tokens,
                checkpoint_groups=cache.layout.state_group_ids if history.saved_tokens else (),
            )
            if plan.checkpoint_groups:
                # Managed Prefill runs alone. Use total capacity here so transient
                # pressure cannot downgrade an otherwise retainable checkpoint.
                previous = cache.covering_history(history)
                usable = self.manager.block_pool.num_gpu_blocks - 1
                if previous is not None and plan.native_blocks + len(previous.blocks) <= usable:
                    return replace(plan, retained=previous, checkpoint_groups=())
            return plan
        if self.hybrid:
            return self.plan(
                request_id, prompt_tokens, lookahead, computed_tokens=request.num_computed_tokens
            )
        if self.manager.prefix_cache_lookup_enabled(request):
            # Only the native scheduling pass records prefix hit statistics and events.
            cached, computed, _ = self.manager.coordinator.find_longest_cache_hit(
                request.block_hashes, request.get_max_cache_hit_length()
            )
            return self.plan(
                request_id,
                prompt_tokens,
                lookahead,
                computed_tokens=computed,
                hit=KVCacheBlocks(cached),
            )
        return self.plan(request_id, prompt_tokens, lookahead)

    def smallest_history_blocks(self, layout: HistoryLayout) -> int:
        """Probe the shortest populate and reuse prompts with one output token."""
        tokens = layout.alignment
        with native_kv_adapter.startup_probe(self.manager) as request_id:
            populate = self.plan(
                request_id,
                tokens + 1,
                0,
                checkpoint_tokens=tokens,
                checkpoint_groups=layout.state_group_ids,
            )
            hit = native_kv_adapter.probe_history_blocks(
                self.manager, layout, cdiv(tokens, self.block_size)
            )
            reuse = self.plan(request_id, tokens + 2, 0, computed_tokens=tokens, hit=hit)
        return max(PrefillBatch([populate]).total_blocks, PrefillBatch([reuse]).total_blocks)
