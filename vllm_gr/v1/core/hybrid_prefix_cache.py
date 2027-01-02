# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Read and fill vLLM's native prefix cache for hybrid Beam requests.

Attention pages can be reused up to any page boundary. A recurrent state fits
only the token position where it was saved, so a hit needs both at the same
position. Native code publishes blocks during allocation. Beam publishes them
only after Prefill has succeeded.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.utils.math_utils import round_down

from vllm_gr.v1.core import native_kv_adapter
from vllm_gr.v1.core.user_kv_cache import CheckpointPlan

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.request import Request

    from vllm_gr.v1.core.prefill_planner import PrefillPlan, PrefillPlanner
    from vllm_gr.v1.core.user_kv_cache import HistoryLayout

# Native GDN runs a one-token suffix as Decode, whose kernels differ from Prefill.
_MIN_SUFFIX_TOKENS = 2


@dataclass(slots=True)
class PrefixCacheSession:
    """What one Beam session read from the cache and may add to it."""

    computed_tokens: int = 0
    saved_tokens: int = 0
    checkpoint_plan: CheckpointPlan | None = None
    # Session-owned references, held until the session closes.
    checkpoints: tuple[KVCacheBlock, ...] = ()
    retention_error: bool = False


class HybridPrefixCache:
    """Read, save and publish prefixes in whole native blocks."""

    def __init__(self, manager: KVCacheManager, layout: HistoryLayout, block_size: int) -> None:
        if block_size % layout.alignment:
            raise ValueError(
                f"Hybrid Beam prefix caching saves states every {block_size} tokens, which "
                f"is not a multiple of the GDN checkpoint alignment {layout.alignment}. "
                "Set enable_prefix_caching=False (--no-enable-prefix-caching)"
            )
        self.manager = manager
        self.layout = layout
        self.block_size = block_size
        # The shortest prompt whose states can be saved.
        self.min_prompt_tokens = block_size + _MIN_SUFFIX_TOKENS

    def lookup(self, request: Request) -> tuple[tuple[tuple[KVCacheBlock, ...], ...], int]:
        """Return the longest prefix that has both its pages and its states."""
        # The request's own limit is 0 when it asks not to read the cache.
        limit = request.get_max_cache_hit_length(
            max(0, request.num_prompt_tokens - _MIN_SUFFIX_TOKENS)
        )
        while limit := round_down(limit, self.block_size):
            cached, computed, _ = self.manager.coordinator.find_longest_cache_hit(
                request.block_hashes, limit
            )
            if computed % self.block_size == 0:
                return (tuple(tuple(group) for group in cached), computed) if computed else ((), 0)
            # An ordinary request can save states inside a block when prefix_match_unit is
            # small. Saving again from there could leave the GDN checkpoint grid.
            limit = computed
        return (), 0

    def tokens_to_save(self, prompt_tokens: int, computed_tokens: int) -> int:
        """Return the last position an identical prompt can resume from, or 0 if it is cached."""
        saved = round_down(max(0, prompt_tokens - _MIN_SUFFIX_TOKENS), self.block_size)
        return saved if saved > computed_tokens else 0

    def smaller_plans(self, planner: PrefillPlanner, plan: PrefillPlan) -> Iterator[PrefillPlan]:
        """Yield the same Prefill without saving states, then also without the hit."""
        if plan.checkpoint_groups:
            yield plan._replace(checkpoint_groups=(), checkpoint_tokens=0)
        if plan.mode == "hit":
            yield planner.plan(plan.request_id, plan.prompt_tokens, plan.lookahead)

    def commit_prefill(self, state: PrefixCacheSession, plan: PrefillPlan) -> None:
        """Reserve unpublished state blocks once native allocation has succeeded."""
        assert state.checkpoint_plan is None
        state.computed_tokens = plan.computed_tokens
        state.saved_tokens = plan.checkpoint_tokens
        if not plan.checkpoint_groups:
            state.checkpoint_plan = CheckpointPlan("reuse", plan.request_id, 0)
            return
        # The Worker counts the offset from the first token that this Prefill computes.
        offset = plan.checkpoint_tokens - plan.computed_tokens
        state.checkpoints = native_kv_adapter.reserve_checkpoints(
            self.manager, plan.request_id, plan.checkpoint_groups, offset
        )
        targets = tuple(
            (group, block.block_id)
            for group, block in zip(plan.checkpoint_groups, state.checkpoints, strict=True)
        )
        state.checkpoint_plan = CheckpointPlan("export", plan.request_id, offset, targets)

    def publish(self, state: PrefixCacheSession, request: Request) -> None:
        """Make the pages and states of a successful Prefill visible to later requests."""
        if not state.checkpoints:
            return
        # Publish the attention group directly. The manager-wide path also publishes the
        # final state of a block-aligned prompt, which OneLA still reads during Decode.
        attention = self.manager.coordinator.single_type_managers[self.layout.attention_group_id]
        attention.cache_blocks(request, state.saved_tokens, replay_boundaries=())
        for group_id, block in zip(self.layout.state_group_ids, state.checkpoints, strict=True):
            self.manager.block_pool.cache_partial_block(
                request=request,
                block=block,
                num_tokens=state.saved_tokens,
                kv_cache_group_id=group_id,
                block_size=self.block_size,
            )

    def release(self, state: PrefixCacheSession) -> None:
        """Drop the session's references. Published states stay cached until evicted."""
        if state.checkpoints:
            self.manager.block_pool.free_blocks(state.checkpoints)
            state.checkpoints = ()
        state.checkpoint_plan = None


def get_hybrid_prefix_cache(scheduler: Any) -> HybridPrefixCache | None:
    return getattr(scheduler, "_gr_hybrid_prefix_cache", None)
