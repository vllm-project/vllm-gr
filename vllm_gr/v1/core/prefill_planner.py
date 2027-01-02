# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Plan the native KV extent and history pins for one Beam Prefill attempt."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

from vllm.utils.math_utils import cdiv

from vllm_gr.v1.core import native_kv_adapter

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.request import Request

    from vllm_gr.v1.core.hybrid_prefix_cache import HybridPrefixCache
    from vllm_gr.v1.core.user_kv_cache import (
        HistoryLayout,
        UserKVCache,
        UserKVSelection,
    )


class PrefillPlan(NamedTuple):
    """Snapshot one attempt. Block identities are fixed, their refcounts remain live."""

    request_id: str
    prompt_tokens: int
    lookahead: int
    computed_tokens: int
    native_blocks: int
    mode: Literal["cold", "hit", "held"]
    held_ids: tuple[int, ...] = ()
    hit_blocks: tuple[tuple[KVCacheBlock, ...], ...] = ()
    selection: UserKVSelection | None = None
    checkpoint_groups: tuple[int, ...] = ()
    # Prompt position of the exported states. User KV keeps it in the selection.
    checkpoint_tokens: int = 0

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
        held: set[int] | None = None
        for plan in plans:
            self.plans[plan.request_id] = plan
            self.query_tokens += plan.query_tokens
            self.new_blocks += plan.new_blocks
            if plan.mode == "held":
                if held is None:
                    held = set()
                held.update(plan.held_ids)
            elif plan.mode == "hit":
                for group in plan.hit_blocks:
                    for block in group:
                        if not block.is_null:
                            pins[block.block_id] = block
        self.pins = tuple(pins.values())
        self.total_blocks = self.new_blocks + len(pins)
        if held:
            held.difference_update(pins)
            self.total_blocks += len(held)

    @property
    def required_free_blocks(self) -> int:
        # Evicting an idle history can move a hit back to the free queue.
        required = self.new_blocks
        for block in self.pins:
            if block.ref_cnt == 0:
                required += 1
        return required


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
        hit_blocks: tuple[tuple[KVCacheBlock, ...], ...] = (),
        held: bool = False,
        selection: UserKVSelection | None = None,
        checkpoint_groups: tuple[int, ...] = (),
        checkpoint_tokens: int = 0,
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
                computed_blocks=hit_blocks or None,
            )
            # PrefillBatch counts idle hits through its pins.
            native_blocks -= sum(
                block.ref_cnt == 0 and not block.is_null for group in hit_blocks for block in group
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
            hit_blocks=hit_blocks,
            mode="held" if held else "hit" if hit_blocks else "cold",
            selection=selection,
            checkpoint_groups=checkpoint_groups,
            checkpoint_tokens=checkpoint_tokens,
        )

    def for_request(
        self,
        request: Request,
        lookahead: int,
        *,
        held: bool,
        cache: UserKVCache | None,
        selection: UserKVSelection | None,
        prefix_cache: HybridPrefixCache | None = None,
    ) -> PrefillPlan:
        """Use the selected history only for a fresh managed allocation."""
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
        if selection is not None:
            assert cache is not None
            return self.plan(
                request_id,
                prompt_tokens,
                lookahead,
                computed_tokens=selection.computed_tokens,
                hit_blocks=cache.computed_blocks(selection),
                selection=selection,
                checkpoint_groups=cache.layout.state_group_ids
                if selection.checkpoint_tokens
                else (),
            )
        if prefix_cache is not None:
            hit_blocks, computed = prefix_cache.lookup(request)
            saved = prefix_cache.tokens_to_save(prompt_tokens, computed)
            return self.plan(
                request_id,
                prompt_tokens,
                lookahead,
                computed_tokens=computed,
                hit_blocks=hit_blocks,
                checkpoint_groups=prefix_cache.layout.state_group_ids if saved else (),
                checkpoint_tokens=saved,
            )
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
                hit_blocks=tuple(tuple(group) for group in cached) if computed else (),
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
                checkpoint_groups=layout.state_group_ids,
            )
            hit = native_kv_adapter.probe_history_blocks(
                self.manager, layout, cdiv(tokens, self.block_size)
            )
            reuse = self.plan(request_id, tokens + 2, 0, computed_tokens=tokens, hit_blocks=hit)
        return max(PrefillBatch([populate]).total_blocks, PrefillBatch([reuse]).total_blocks)
