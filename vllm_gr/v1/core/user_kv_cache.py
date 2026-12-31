# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""EngineCore-owned history pages in the native KV arena."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from vllm_gr.user_kv import UserKVPrefillPlan, UserKVRef, history_token_digest
from vllm_gr.v1.beam.batch_contracts import GRAdmissionError

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.engine import EngineCoreRequest

    from vllm_gr.config.models import UserKVConfig

_UserKey = tuple[str, str | None, str]


class UserKVPrefillUnavailable(ValueError):
    """No exact managed Prefill capture covers the requested geometry."""


class UserKVGraphPolicy(Protocol):
    """Validate the execution shapes available to a managed request."""

    def validate_deployment(self, width: int, batch_sizes: tuple[int, ...]) -> None: ...

    def validate_decode_width(self, width: int, *, batch_size: int = 1) -> None: ...

    def validate_prefill(
        self, query_tokens: int, kv_tokens: int, *, batch_size: int = 1
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class _History:
    ref: UserKVRef
    blocks: tuple[KVCacheBlock, ...]
    prompt_length: int


@dataclass(slots=True)
class UserKVSessionState:
    ref: UserKVRef
    key: _UserKey
    epoch: int | None = None
    plan: UserKVPrefillPlan | None = None
    source: _History | None = None
    pending: _History | None = None
    retry_cold_prefill: bool = False
    prompt_length: int = 0
    fallback_history: _History | None = None

    @property
    def computed_tokens(self) -> int:
        return self.plan.cached_tokens if self.plan else 0

    @property
    def protected_history(self) -> _History | None:
        return self.source or self.fallback_history


@dataclass(frozen=True, slots=True)
class UserKVBatchPrefillPlan:
    """One scheduling attempt, in caller order. Native requests own the block tables."""

    request_ids: tuple[str, ...]
    prompt_tokens: tuple[int, ...]
    cached_tokens: tuple[int, ...]

    @property
    def query_tokens(self) -> tuple[int, ...]:
        return tuple(
            length - cached
            for length, cached in zip(self.prompt_tokens, self.cached_tokens, strict=True)
        )


class UserKVCache:
    """Keep one published history version per user and account for its pins."""

    def __init__(
        self,
        manager: KVCacheManager,
        config: UserKVConfig,
        block_size: int,
        graph_policy: UserKVGraphPolicy,
    ) -> None:
        assert config.namespace is not None and config.max_users and config.max_blocks
        self.manager = manager
        self.namespace = config.namespace
        self.max_users = config.max_users
        self.max_blocks = config.max_blocks
        self.block_size = block_size
        self.graph_policy = graph_policy
        # Earlier providers expose only width and Prefill validation. Absence
        # of repeat qualification always means a full populate.
        self._supports_repeat = getattr(graph_policy, "supports_repeat_prefill", None)
        self.epoch = 0
        self._entries: OrderedDict[_UserKey, _History] = OrderedDict()
        self._resident_blocks = 0

    def admit(
        self, request: EngineCoreRequest, data: object, width: int, *, batch_size: int = 1
    ) -> UserKVSessionState:
        ref = UserKVRef.from_wire(data)
        tokens = request.prompt_token_ids
        if tokens is None or ref.history_length > len(tokens):
            raise ValueError("user_kv history_length exceeds the real token prompt")
        if history_token_digest(tokens[: ref.history_length]) != ref.history_digest:
            raise ValueError("user_kv history_digest does not match the real token prompt")
        history_blocks = ref.history_length // self.block_size
        if ref.operation == "populate" and not 0 < history_blocks <= self.max_blocks:
            raise ValueError("user_kv populate requires complete history pages within its budget")
        self.graph_policy.validate_decode_width(width, batch_size=batch_size)
        state = UserKVSessionState(ref, (self.namespace, request.cache_salt, ref.uid))
        self._matching_history(state)
        return state

    def validate_populate_budget(self, states: Mapping[str, UserKVSessionState]) -> None:
        """Reject impossible atomic writes before reservation, even with an empty LRU."""
        if next(iter(states.values())).ref.operation != "populate":
            return
        blocks = sum(state.ref.history_length // self.block_size for state in states.values())
        if len(states) > self.max_users or blocks > self.max_blocks:
            raise ValueError("user_kv populate batch exceeds max_users or max_blocks")

    def _matching_history(self, state: UserKVSessionState) -> _History | None:
        history = self._entries.get(state.key)
        if history is None or history.ref.history_version != state.ref.history_version:
            return None
        if (
            history.ref.history_length != state.ref.history_length
            or history.ref.history_digest != state.ref.history_digest
        ):
            raise GRAdmissionError("user_kv history changed without a new history_version")
        return history

    def _lookup_history(
        self, state: UserKVSessionState, prompt_length: int, *, batch_size: int
    ) -> UserKVPrefillPlan:
        history = self._matching_history(state)
        source = None if state.retry_cold_prefill else history
        pages = min(len(source.blocks), (prompt_length - 1) // self.block_size) if source else 0
        computed = pages * self.block_size
        fallback_history: _History | None = None
        if batch_size == 1 and state.ref.operation == "populate":
            # Keep the provenance of the original cold fill. A later hit only
            # computes a suffix and must never become the source of the pages.
            self._validate_prefill_shape(prompt_length, prompt_length)
            if not (
                source is not None
                and computed
                and self._supports_repeat is not None
                and self._supports_repeat(
                    prompt_length, prompt_length - computed, source.prompt_length
                )
            ):
                computed = 0
        elif batch_size == 1:
            try:
                self.graph_policy.validate_prefill(prompt_length - computed, prompt_length)
            except UserKVPrefillUnavailable as warm_error:
                if not pages:
                    raise GRAdmissionError(str(warm_error)) from warm_error
                try:
                    self.graph_policy.validate_prefill(prompt_length, prompt_length)
                except UserKVPrefillUnavailable as cold_error:
                    raise UserKVPrefillUnavailable(
                        f"Warm Prefill unavailable: {warm_error}. "
                        f"Cold Prefill fallback unavailable: {cold_error}"
                    ) from cold_error
                # Keep the directory pin; the cold request needs its own pages.
                fallback_history, source, computed = source, None, 0
            except ValueError as error:
                raise GRAdmissionError(str(error)) from error
        state.epoch = self.epoch
        state.prompt_length = prompt_length
        state.source = source if computed else None
        state.fallback_history = fallback_history
        state.plan = UserKVPrefillPlan(state.ref.operation, computed)
        return state.plan

    def plan_prefill(self, state: UserKVSessionState, prompt_length: int) -> UserKVPrefillPlan:
        return self._lookup_history(state, prompt_length, batch_size=1)

    def _validate_prefill_shape(
        self, query_tokens: int, kv_tokens: int, *, batch_size: int = 1
    ) -> None:
        try:
            if batch_size == 1:
                self.graph_policy.validate_prefill(query_tokens, kv_tokens)
            else:
                self.graph_policy.validate_prefill(query_tokens, kv_tokens, batch_size=batch_size)
        except ValueError as error:
            raise GRAdmissionError(str(error)) from error

    def plan_batch_prefill(
        self,
        states: Mapping[str, UserKVSessionState],
        request_ids: tuple[str, ...],
        prompt_tokens: tuple[int, ...],
    ) -> UserKVBatchPrefillPlan:
        """Re-resolve after queueing, then check the one graph used by all members."""
        batch_size = len(request_ids)
        for request_id, length in zip(request_ids, prompt_tokens, strict=True):
            state = states[request_id]
            if batch_size == 1:
                self.plan_prefill(state, length)
            else:
                self._lookup_history(state, length, batch_size=batch_size)
        plan = UserKVBatchPrefillPlan(
            request_ids, prompt_tokens, tuple(states[r].computed_tokens for r in request_ids)
        )
        if batch_size > 1:
            self._validate_prefill_shape(
                sum(plan.query_tokens), max(prompt_tokens), batch_size=batch_size
            )
        return plan

    def computed_blocks(self, state: UserKVSessionState) -> tuple[KVCacheBlocks, int, int]:
        if state.source is None:
            return self.manager.empty_kv_cache_blocks, 0, 0
        pages = state.computed_tokens // self.block_size
        blocks = self.manager.create_kv_cache_blocks((list(state.source.blocks[:pages]),))
        return blocks, state.computed_tokens, 0

    def record_hit(self, state: UserKVSessionState) -> None:
        if state.source is not None and state.ref.operation == "reuse":
            self._entries.move_to_end(state.key)

    def stage(
        self, state: UserKVSessionState, request_id: str, dispatched_ids: tuple[int, ...]
    ) -> None:
        pages = state.ref.history_length // self.block_size
        groups = self.manager.get_blocks(request_id).blocks
        blocks = tuple(groups[0][:pages]) if len(groups) == 1 else ()
        if (
            state.epoch != self.epoch
            or len(blocks) != pages
            or any(block.is_null or block.ref_cnt < 1 for block in blocks)
            or tuple(block.block_id for block in blocks) != dispatched_ids[:pages]
        ):
            raise ValueError("user_kv Prefill receipt does not match the live history pages")
        self.manager.block_pool.touch(blocks)
        state.pending = _History(state.ref, blocks, state.prompt_length)

    @staticmethod
    def _idle(history: _History) -> bool:
        return all(block.ref_cnt == 1 for block in history.blocks)

    def _remove(self, key: _UserKey) -> None:
        history = self._entries.pop(key)
        self._resident_blocks -= len(history.blocks)
        self.manager.block_pool.free_blocks(reversed(history.blocks))

    def evict_idle(self, active: Collection[UserKVSessionState] | None = None) -> bool:
        """Protect all selected histories even before the native admission pins exist."""
        protected = {state.key for state in active or () if state.protected_history is not None}
        for state in active or ():
            if state.ref.operation != "populate":
                continue
            old = self._entries.get(state.key)
            if (
                old is not None
                and old.ref.history_version != state.ref.history_version
                and state.key not in protected
                and self._idle(old)
            ):
                self._remove(state.key)
                return True
        for key, history in self._entries.items():
            if key not in protected and self._idle(history):
                self._remove(key)
                return True
        return False

    def can_reclaim_source(self, state: UserKVSessionState) -> bool:
        source = state.source
        return source is not None and self._entries.get(state.key) is source and self._idle(source)

    def reclaimable_blocks(self, retained: Collection[UserKVSessionState]) -> int:
        """Count idle directory pins outside the retained histories."""
        protected = {state.key for state in retained if state.source is not None}
        return sum(
            len(history.blocks)
            for key, history in self._entries.items()
            if key not in protected and self._idle(history)
        )

    def reclaim_idle_sources(self, states: Collection[UserKVSessionState]) -> None:
        """Verify all selected sources before releasing any directory pins."""
        if not all(self.can_reclaim_source(state) for state in states):
            raise ValueError("user_kv cannot safely reclaim histories for batch Prefill")
        for state in states:
            self._remove(state.key)
            state.source = None
            state.plan = None

    def prepare_cold_prefill_retry(self, state: UserKVSessionState, prompt_length: int) -> bool:
        """Reclaim an idle hit that pins extra pages after a failed native allocation."""
        if state.retry_cold_prefill:
            raise ValueError("user_kv could not reserve KV capacity on the cold Prefill retry")
        source = state.source
        if source is None or state.computed_tokens // self.block_size >= len(source.blocks):
            return False
        if self._entries.get(state.key) is not source or not self._idle(source):
            raise ValueError("user_kv cannot safely reclaim its history for a cold Prefill retry")
        self._validate_prefill_shape(prompt_length, prompt_length)
        self._remove(state.key)
        state.source = None
        state.plan = None
        state.retry_cold_prefill = True
        return True

    def publish(self, state: UserKVSessionState) -> bool:
        return self.publish_batch((state,))

    def publish_batch(self, states: Collection[UserKVSessionState]) -> bool:
        """Preflight every replacement and LRU victim before transferring any pins."""
        incoming: dict[_UserKey, _History] = {}
        users = len(self._entries)
        blocks = self._resident_blocks
        for state in states:
            pending = state.pending
            if state.epoch != self.epoch or state.key in incoming:
                return False
            previous = self._entries.get(state.key)
            if pending is None:
                if (
                    state.ref.operation != "populate"
                    or previous is None
                    or previous is not state.source
                ):
                    return False
                incoming[state.key] = previous
                continue
            incoming[state.key] = pending
            if previous is None:
                users += 1
            elif previous.ref == pending.ref:
                continue
            elif previous.ref.history_version == pending.ref.history_version or not self._idle(
                previous
            ):
                return False
            else:
                blocks -= len(previous.blocks)
            blocks += len(pending.blocks)
        victims = []
        for key, history in self._entries.items():
            if users <= self.max_users and blocks <= self.max_blocks:
                break
            if key not in incoming and self._idle(history):
                victims.append(key)
                users -= 1
                blocks -= len(history.blocks)
        if users > self.max_users or blocks > self.max_blocks:
            return False
        for key in victims:
            self._remove(key)
        for state in states:
            pending = incoming[state.key]
            previous = self._entries.get(state.key)
            if previous is not None:
                if previous.ref == pending.ref:
                    self._release_pending(state)
                    self._entries.move_to_end(state.key)
                    continue
                self._remove(state.key)
            self._entries[state.key] = pending
            self._resident_blocks += len(pending.blocks)
            state.pending = None
        return True

    def _release_pending(self, state: UserKVSessionState) -> None:
        if state.pending is not None:
            self.manager.block_pool.free_blocks(reversed(state.pending.blocks))
            state.pending = None

    def release(self, state: UserKVSessionState) -> None:
        self._release_pending(state)
        state.source = None
        state.fallback_history = None

    def reset(self, reset_native: Callable[[], bool]) -> bool:
        """Release directory pins for an idle native reset and commit on success."""
        pool = self.manager.block_pool
        histories = tuple(self._entries.values())
        # Native reset permits only the reserved null block to remain in use.
        # With resident history, first rule out other blocks and borrowers.
        if histories and (
            pool.get_num_free_blocks() + self._resident_blocks != pool.num_gpu_blocks - 1
            or any(not self._idle(history) for history in histories)
        ):
            return False

        released = []
        succeeded = False
        try:
            for history in histories:
                pool.free_blocks(reversed(history.blocks))
                released.append(history)
            succeeded = reset_native()
        finally:
            if not succeeded:
                for history in released:
                    pool.touch(history.blocks)
        if succeeded:
            self._entries.clear()
            self._resident_blocks = 0
            self.epoch += 1
        return succeeded


def get_user_kv_cache(scheduler: Any) -> UserKVCache | None:
    return getattr(scheduler, "_gr_user_kv_cache", None)
