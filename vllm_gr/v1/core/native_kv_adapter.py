# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Bridge Beam scheduling and User KV history to vLLM's native KV managers.

Only the prompt guards on the manager and its groups outlive a scheduling
pass. Lookup, allocation and coordinator overrides belong to one pass.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import MambaManager

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

    from vllm_gr.v1.core.hybrid_prefix_cache import HybridPrefixCache, PrefixCacheSession
    from vllm_gr.v1.core.prefill_planner import PrefillPlan
    from vllm_gr.v1.core.sched.beam_session import GRSessionState
    from vllm_gr.v1.core.user_kv_cache import (
        HistoryLayout,
        UserKVCache,
        UserKVSessionState,
    )


@contextmanager
def _without_native_checkpoints(manager: KVCacheManager) -> Iterator[None]:
    """Drop native Prefill checkpoints from block estimates.

    Beam allocation delays native caching, so native code never creates them,
    but its estimate still adds one block per state group.
    """
    natives = [
        native
        for native in manager.coordinator.single_type_managers
        if isinstance(native, MambaManager) and native.has_prefill_checkpoint_blocks
    ]
    try:
        for native in natives:
            native.has_prefill_checkpoint_blocks = False
        yield
    finally:
        for native in natives:
            native.has_prefill_checkpoint_blocks = True


def get_num_hybrid_blocks_to_allocate(
    manager: KVCacheManager,
    request_id: str,
    num_prompt_tokens: int,
    num_computed_tokens: int,
    *,
    lookahead: int,
    computed_blocks: tuple[Sequence[KVCacheBlock], ...] | None = None,
) -> int:
    # Mirror allocate_slots at Prefill. Full attention reserves Decode lookahead,
    # while the main-model length for native GDN state remains the prompt length.
    with _without_native_checkpoints(manager):
        return manager.coordinator.get_num_blocks_to_allocate(
            request_id=request_id,
            num_tokens=num_prompt_tokens + lookahead,
            new_computed_blocks=(
                manager.empty_kv_cache_blocks.blocks if computed_blocks is None else computed_blocks
            ),
            num_encoder_tokens=0,
            total_computed_tokens=num_computed_tokens,
            num_local_computed_tokens=num_computed_tokens,
            num_tokens_main_model=num_prompt_tokens,
            prefill_end=num_prompt_tokens,
            num_prompt_tokens=num_prompt_tokens,
        )


@contextmanager
def startup_probe(manager: KVCacheManager) -> Iterator[str]:
    """Native Mamba estimates materialize an empty request table even on a miss."""
    request_id = f"user-kv-startup-{uuid4().hex}"
    try:
        yield request_id
    finally:
        for native in manager.coordinator.single_type_managers:
            native.free(request_id)


def probe_history_blocks(
    manager: KVCacheManager, layout: HistoryLayout, pages: int
) -> tuple[tuple[KVCacheBlock, ...], ...]:
    """Model pinned pages and final states without borrowing from the live pool."""
    blocks = [
        KVCacheBlock(block_id=i + 1, ref_cnt=1) for i in range(pages + len(layout.state_group_ids))
    ]
    return history_blocks(
        manager, layout.attention_group_id, tuple(blocks[:pages]), tuple(blocks[pages:])
    )


def history_blocks(
    manager: KVCacheManager,
    attention_group_id: int,
    pages: tuple[KVCacheBlock, ...],
    states: tuple[KVCacheBlock, ...],
) -> tuple[tuple[KVCacheBlock, ...], ...]:
    """Place each recurrent state at the final page of the attention hit."""
    if not states:
        return (pages,)
    skipped = (manager.block_pool.null_block,) * (len(pages) - 1)
    groups = [(*skipped, block) for block in states]
    groups.insert(attention_group_id, pages)
    return tuple(groups)


def reserve_checkpoints(
    manager: KVCacheManager, request_id: str, state_group_ids: tuple[int, ...], offset: int
) -> tuple[KVCacheBlock, ...]:
    """Register detached GDN destinations and retain a reference for the caller.

    The offset counts from the first token that this Prefill computes.
    """
    pool = manager.block_pool
    blocks = tuple(pool.get_new_blocks(len(state_group_ids)))
    # The native Scheduler drops its own reference after the exporting step.
    pool.touch(blocks)
    for group_id, block in zip(state_group_ids, blocks, strict=True):
        native = manager.coordinator.single_type_managers[group_id]
        assert isinstance(native, MambaManager)
        native._pending_prefill_checkpoints[request_id] = (offset, block)
    return blocks


def _checkpoint_dispatch_error(
    exports: object,
    request_id: str,
    state: UserKVSessionState | PrefixCacheSession,
) -> str | None:
    # A managed Prefill owns the whole step. Even an extra export could
    # overwrite a block that belongs to another history.
    plan = state.checkpoint_plan
    if plan is None or plan.request_id != request_id:
        return "Missing or mismatched GDN checkpoint plan"
    if state.retention_error:
        return "Native retained blocks do not match GDN checkpoint reservations"
    if plan.action != "export":
        if exports is None or (isinstance(exports, dict) and not exports):
            return None
        return f"Unexpected GDN checkpoint export on {plan.action}"
    if not plan.destinations or len(state.checkpoints) != len(plan.destinations):
        return "Missing GDN checkpoint reservations"
    if (
        not isinstance(exports, dict)
        or len(exports) != len(plan.destinations)
        or any(type(group_id) is not int for group_id in exports)
    ):
        return "GDN checkpoint groups do not match the history layout"
    for (group_id, block_id), block in zip(plan.destinations, state.checkpoints, strict=True):
        if group_id not in exports:
            return "GDN checkpoint groups do not match the history layout"
        group = exports[group_id]
        if not isinstance(group, dict) or len(group) != 1 or request_id not in group:
            return f"GDN checkpoint request mismatch in group {group_id}"
        target = group[request_id]
        if (
            not isinstance(target, tuple)
            or len(target) != 2
            or type(target[0]) is not int
            or type(target[1]) is not int
        ):
            return f"Malformed GDN checkpoint target in group {group_id}"
        offset, destination = target
        if offset != plan.offset:
            return f"GDN checkpoint offset mismatch in group {group_id}"
        if destination != block_id or block.block_id != block_id:
            return f"GDN checkpoint destination mismatch in group {group_id}"
    return None


def guard_checkpoint_dispatch(
    output: SchedulerOutput,
    request_id: str,
    state: UserKVSessionState | PrefixCacheSession,
) -> str | None:
    """Suppress mismatched checkpoint writes without changing block ownership."""
    error = _checkpoint_dispatch_error(
        getattr(output, "mamba_prefill_checkpoints", None), request_id, state
    )
    if error is not None:
        output.mamba_prefill_checkpoints = None
    return error


def _prompt_only(
    cache_blocks: Callable[[Request, int], None], hybrid: bool
) -> Callable[[Request, int], None]:
    """Generated tokens are placeholders. OneLA also owns the hybrid prompt states."""

    def cache_prompt(request: Request, num_computed_tokens: int) -> None:
        if getattr(request, "gr_batch_request", None) is not None:
            if hybrid:
                return None
            num_computed_tokens = min(num_computed_tokens, request.num_prompt_tokens)
        return cache_blocks(request, num_computed_tokens)

    return cache_prompt


def install_prompt_cache_guard(manager: KVCacheManager, *, hybrid: bool) -> None:
    """Cover asynchronous output and free even after the schedule has returned."""
    original = getattr(manager, "cache_blocks", None)
    if not callable(original) or getattr(manager, "_gr_prompt_cache_guard", False):
        return
    hybrid = hybrid and manager.enable_caching

    def skip_beam_request(cache_on_free: Callable[[Request], None]) -> Callable[[Request], None]:
        def cache_ordinary(request: Request) -> None:
            if getattr(request, "gr_batch_request", None) is None:
                cache_on_free(request)

        return cache_ordinary

    if hybrid:
        for native in manager.coordinator.single_type_managers:
            native.cache_blocks_on_free = skip_beam_request(native.cache_blocks_on_free)
    manager.cache_blocks = _prompt_only(original, hybrid)
    manager._gr_prompt_cache_guard = True


@contextmanager
def guard_coordinator_cache(manager: KVCacheManager, *, hybrid: bool) -> Iterator[None]:
    """Scope the coordinator's direct publication path to the native schedule."""
    coordinator = manager.coordinator
    original = coordinator.cache_blocks
    patch = getattr(manager, "_gr_cache_blocks_patch", None)
    if patch is None or patch[0] is not original or patch[1] != hybrid:
        patch = (original, hybrid, _prompt_only(original, hybrid))
        manager._gr_cache_blocks_patch = patch
    coordinator.cache_blocks = patch[2]
    try:
        yield
    finally:
        coordinator.cache_blocks = original


class NativeKVAdapter:
    """Adapt native lookup and allocation for one scheduling pass.

    The scheduler owns admission and retry decisions. It checks failed_prefill
    only after the native methods have been restored.
    """

    def __init__(
        self,
        manager: KVCacheManager,
        owner: GRSessionState | None,
        cache: UserKVCache | None,
        *,
        hybrid: bool,
        plans: Mapping[str, PrefillPlan] | None = None,
        prefix_cache: HybridPrefixCache | None = None,
    ) -> None:
        self.manager = manager
        self.owner = owner
        request_ids = owner.request_ids if owner is not None else ()
        self.owner_ids = frozenset(request_ids)
        self.cache = cache
        self.user_kv = owner.user_kv if owner is not None else None
        assert self.user_kv is None or cache is not None
        self.managed_id = request_ids[0] if self.user_kv is not None else None
        self.prefix = owner.prefix if owner is not None else None
        assert self.prefix is None or prefix_cache is not None
        self.prefix_cache = prefix_cache
        self.checkpoint_state = self.user_kv if self.user_kv is not None else self.prefix
        # Every hybrid Beam owner needs these guards, even if it neither reads nor saves.
        self.hybrid_caching = hybrid and manager.enable_caching and owner is not None
        self.plans = plans
        plan = plans[self.managed_id] if plans is not None and self.managed_id is not None else None
        self.user_plan = plan if plan is not None and plan.mode != "held" else None
        self.failed_prefill = False

    @contextmanager
    def allocation(self) -> Iterator[None]:
        """Scope lookup and allocation overrides to the native scheduler call."""
        manager = self.manager
        self._allocate = manager.allocate_slots
        self._lookup = (
            manager.get_computed_blocks
            if self.user_plan is not None or self.hybrid_caching
            else None
        )
        self._take = (
            manager.take_mamba_prefill_checkpoints
            if self.hybrid_caching
            and self.checkpoint_state is not None
            and self.plans is not None
            and all(plan.mode != "held" for plan in self.plans.values())
            else None
        )
        try:
            if self._lookup is not None:
                manager.get_computed_blocks = self._computed_blocks
            if self._take is not None:
                manager.take_mamba_prefill_checkpoints = self._take_checkpoints
            manager.allocate_slots = self._allocate_slots
            yield
        finally:
            manager.allocate_slots = self._allocate
            if self._lookup is not None:
                manager.get_computed_blocks = self._lookup
            if self._take is not None:
                manager.take_mamba_prefill_checkpoints = self._take

    def _take_checkpoints(
        self,
    ) -> tuple[dict[int, dict[str, tuple[int, int]]], list[KVCacheBlock]]:
        """Reconcile step pins before the native scheduler queues their release."""
        state = self.checkpoint_state
        assert self._take is not None and state is not None
        plan = state.checkpoint_plan
        if plan is None:
            return self._take()

        groups = [
            group
            for group in self.manager.coordinator.single_type_managers
            if isinstance(group, MambaManager)
        ]
        reserved = state.checkpoints
        pending = [
            block for group in groups for _, block in group._pending_prefill_checkpoints.values()
        ]
        exports, retained = self._take()
        # A partial drain would let new_step_starts() release the same pin
        # again. Remove only this request's leftovers, even on a zero-export step.
        stale = False
        for group in groups:
            if group._pending_prefill_checkpoints.pop(plan.request_id, None) is not None:
                stale = True
        if not stale and not reserved and not pending and retained == []:
            return exports, retained

        # Detached destinations belong exclusively to this step and the
        # session until collection. Native rollback drops just the step pin.
        expected = {id(block): block for block in reserved}
        if (
            stale
            or not isinstance(retained, list)
            or len(expected) != len(reserved)
            or len(pending) != len(expected)
            or len(retained) != len(expected)
            or {id(block) for block in pending} != expected.keys()
            or {id(block) for block in retained} != expected.keys()
            or any(block.ref_cnt != 2 for block in reserved)
        ):
            state.retention_error = True
            # Neither list is authoritative on failure. Queue each live step
            # pin once at the native fence, leaving the session pin untouched.
            return {}, [block for block in expected.values() if block.ref_cnt > 1]
        return exports, retained

    def _computed_blocks(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int]:
        plan = self.user_plan
        if plan is not None and request.request_id == self.managed_id:
            assert (
                self.cache is not None and self.user_kv is not None and plan.selection is not None
            )
            if plan.mode == "cold" or not self.cache.is_current(self.user_kv, plan.selection):
                return self.manager.empty_kv_cache_blocks, 0, 0
            return KVCacheBlocks(plan.hit_blocks), plan.computed_tokens, 0
        if self.hybrid_caching and request.request_id in self.owner_ids:
            hit = self.plans.get(request.request_id) if self.plans is not None else None
            if self.prefix is not None and hit is not None and hit.mode == "hit":
                # Admission pinned these blocks for this scheduling pass.
                return KVCacheBlocks(hit.hit_blocks), hit.computed_tokens, 0
            return self.manager.empty_kv_cache_blocks, 0, 0
        assert self._lookup is not None
        return self._lookup(request, max_cache_hit_length)

    def _allocate_slots(
        self, request: Request, num_new_tokens: int, *args: Any, **kwargs: Any
    ) -> KVCacheBlocks | None:
        owner = self.owner
        if owner is not None:
            if request.request_id not in self.owner_ids:
                raise RuntimeError("Asynchronous scheduling allocation escaped the execution owner")
            if self.hybrid_caching and request.num_computed_tokens >= request.num_prompt_tokens:
                # Prefill reserved every page. Native growth would retire OneLA's prompt states.
                return self.manager.empty_kv_cache_blocks
            computed = request.num_computed_tokens + kwargs.get("num_new_computed_tokens", 0)
            plan = self.plans[request.request_id] if self.plans is not None else None
            extent = (
                plan.extent
                if plan is not None
                else request.num_prompt_tokens + owner.max_decode_steps
            )
            kwargs["num_lookahead_tokens"] = max(0, extent - computed - num_new_tokens)

        if self.hybrid_caching and self.cache is None:
            result = self._allocate_with_prefix(request, num_new_tokens, *args, **kwargs)
        elif self.cache is None:
            result = self._allocate(request, num_new_tokens, *args, **kwargs)
        else:
            result = self._allocate_with_history(request, num_new_tokens, *args, **kwargs)
        if result is None and owner is not None and owner.issued_stages:
            raise RuntimeError(
                "Asynchronous scheduling lost reserved KV capacity after Beam generation"
            )
        return result

    def _allocate_with_prefix(
        self, request: Request, num_new_tokens: int, *args: Any, **kwargs: Any
    ) -> KVCacheBlocks | None:
        """Allocate without publishing. A failed Prefill must not leave cache entries."""
        plan = self.plans[request.request_id] if self.plans is not None else None
        kwargs["delay_cache_blocks"] = True
        with _without_native_checkpoints(self.manager):
            result = self._allocate(request, num_new_tokens, *args, **kwargs)
        if result is not None and self.prefix is not None and plan is not None:
            assert self.prefix_cache is not None
            # Admission has already counted the blocks for the saved states.
            self.prefix_cache.commit_prefill(self.prefix, plan)
        return result

    def _allocate_with_history(
        self, request: Request, num_new_tokens: int, *args: Any, **kwargs: Any
    ) -> KVCacheBlocks | None:
        cache = self.cache
        assert cache is not None
        user_kv = self.user_kv
        managed = user_kv is not None and request.request_id == self.managed_id
        plan = self.user_plan if managed else None
        if managed or self.hybrid_caching:
            # Do not publish APC entries before successful sampling.
            kwargs["delay_cache_blocks"] = True
        # Admission and every allocation retry can evict the covering snapshot.
        # Keep the full export budget until allocation succeeds.
        if plan is not None and plan.checkpoint_groups:
            kwargs["reserved_blocks"] = kwargs.get("reserved_blocks", 0) + len(
                plan.checkpoint_groups
            )

        selection = plan.selection if plan is not None else None
        source = selection.source if selection is not None else None

        with _without_native_checkpoints(self.manager) if self.hybrid_caching else nullcontext():
            while True:
                if selection is not None:
                    assert user_kv is not None
                    if not cache.is_current(user_kv, selection):
                        return None
                result = self._allocate(request, num_new_tokens, *args, **kwargs)
                if selection is not None:
                    assert user_kv is not None
                    if not cache.is_current(user_kv, selection):
                        # This fresh request held no blocks before the attempt. Leave
                        # step-owned copy references to the native scheduler.
                        if result is not None:
                            self.manager.free(request)
                        return None
                if result is not None or not cache.evict_idle(source):
                    break

        if plan is not None:
            if result is None:
                self.failed_prefill = True
                return None
            assert user_kv is not None and selection is not None
            cache.commit_prefill(user_kv, selection, plan.request_id, plan.checkpoint_groups)
        return result
