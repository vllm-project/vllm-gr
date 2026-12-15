# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""EngineCore-owned history pages in the native KV arena."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from vllm_gr.user_kv import (
    UserKVRef,
    history_token_digest,
    normalize_user_kv_hot_users,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.engine import EngineCoreRequest

    from vllm_gr.config.models import UserKVConfig

_UserKey = tuple[str, str | None, str]


class UserKVGraphPolicy(Protocol):
    """Validate the execution shapes available to a managed request."""

    def validate_decode_width(self, width: int) -> None: ...

    def validate_prefill(self, query_tokens: int, kv_tokens: int) -> None: ...


@dataclass(frozen=True, slots=True)
class _History:
    ref: UserKVRef
    blocks: tuple[KVCacheBlock, ...]


@dataclass(slots=True)
class UserKVSessionState:
    ref: UserKVRef
    key: _UserKey
    epoch: int | None = None
    computed_tokens: int = 0
    source: _History | None = None
    pending: _History | None = None
    retry_cold_prefill: bool = False
    auto_retain: bool = False


class UserKVCache:
    """Keep one published history version per user and apply hot-user priority."""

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
        initial_hot_users = None if config.hot_users is None else frozenset(config.hot_users)
        self._applied_hot_users = initial_hot_users
        self._requested_hot_users = initial_hot_users
        self._pending_evictions: set[_UserKey] = set()
        self.epoch = 0
        self._entries: OrderedDict[_UserKey, _History] = OrderedDict()
        self._resident_blocks = 0

    @property
    def hot_users(self) -> frozenset[str] | None:
        """Applied hot-user priority; None means the priority policy is disabled."""
        return self._applied_hot_users

    @property
    def requested_hot_users(self) -> frozenset[str] | None:
        """Requested hot-user priority, before the next safe-point policy apply."""
        return self._requested_hot_users

    @property
    def hot_user_count(self) -> int | None:
        return None if self._applied_hot_users is None else len(self._applied_hot_users)

    @property
    def requested_hot_user_count(self) -> int | None:
        return None if self._requested_hot_users is None else len(self._requested_hot_users)

    @property
    def has_pending_policy(self) -> bool:
        return self._requested_hot_users != self._applied_hot_users or bool(self._pending_evictions)

    def is_hot_user(self, uid: str) -> bool:
        return self._applied_hot_users is not None and uid in self._applied_hot_users

    def should_auto_retain(self, state: UserKVSessionState) -> bool:
        """Whether a successful reuse miss may establish hot HBM residency."""
        if (
            state.source is not None
            or state.ref.operation != "reuse"
            or not self.is_hot_user(state.ref.uid)
        ):
            return False
        pages = state.ref.history_length // self.block_size
        return bool(0 < pages <= self.max_blocks)

    @staticmethod
    def _required_policy_users(value: object, name: str) -> frozenset[str]:
        users = normalize_user_kv_hot_users(value, name=name)
        if users is None:
            raise ValueError(f"{name} must be a list of nonempty user IDs")
        return frozenset(users)

    def request_hot_users(self, hot_users: object) -> None:
        """Queue a hot-user priority change for the next scheduling safe point.

        ``None`` disables hot priority without immediately evicting resident histories.
        A list (including an empty list) enables it. Previously hot UIDs that are no
        longer listed become eligible for asynchronous idle reclamation when this
        request is applied.
        """
        users = normalize_user_kv_hot_users(hot_users)
        requested = None if users is None else frozenset(users)
        self._requested_hot_users = requested
        if requested is None:
            self._pending_evictions.clear()
        else:
            self._pending_evictions = {
                key for key in self._pending_evictions if key[2] not in requested
            }

    def request_hot_user_update(self, *, add: object = (), remove: object = ()) -> None:
        """Queue promotions and demotions relative to the requested hot-user set."""
        added = self._required_policy_users(add, "add")
        removed = self._required_policy_users(remove, "remove")
        if added & removed:
            raise ValueError("user IDs cannot be added and removed in the same hot-user update")
        if not added and not removed:
            return
        current = self._requested_hot_users
        if current is None:
            if not added:
                return
            target: set[str] = set()
        else:
            target = set(current)
        target.update(added)
        target.difference_update(removed)
        self.request_hot_users(tuple(sorted(target)))

    def apply_residency_policy(self) -> int:
        """Apply a queued priority change at a scheduler-safe point.

        Returns the number of idle HBM histories reclaimed from demoted users.
        """
        target = self._requested_hot_users
        previous = self._applied_hot_users
        if target is None:
            self._applied_hot_users = None
            self._pending_evictions.clear()
            return 0
        if previous is not None:
            demoted = previous - target
            if demoted:
                for key in self._entries:
                    if key[2] in demoted:
                        self._pending_evictions.add(key)
        self._pending_evictions = {key for key in self._pending_evictions if key[2] not in target}
        self._applied_hot_users = target
        return self._reclaim_demoted()

    def _reclaim_demoted(self) -> int:
        reclaimed = 0
        for key in tuple(self._pending_evictions):
            history = self._entries.get(key)
            if history is None:
                self._pending_evictions.discard(key)
                continue
            if self.is_hot_user(key[2]):
                self._pending_evictions.discard(key)
                continue
            if self._idle(history):
                self._remove(key)
                self._pending_evictions.discard(key)
                reclaimed += 1
        return reclaimed

    def admit(self, request: EngineCoreRequest, data: object, width: int) -> UserKVSessionState:
        ref = UserKVRef.from_wire(data)
        tokens = request.prompt_token_ids
        if tokens is None or ref.history_length > len(tokens):
            raise ValueError("user_kv history_length exceeds the real token prompt")
        if history_token_digest(tokens[: ref.history_length]) != ref.history_digest:
            raise ValueError("user_kv history_digest does not match the real token prompt")
        history_blocks = ref.history_length // self.block_size
        if ref.operation == "populate" and not 0 < history_blocks <= self.max_blocks:
            raise ValueError("user_kv populate requires complete history pages within its budget")
        self.graph_policy.validate_decode_width(width)
        state = UserKVSessionState(ref, (self.namespace, request.cache_salt, ref.uid))
        self._matching_history(state)
        return state

    def _matching_history(self, state: UserKVSessionState) -> _History | None:
        history = self._entries.get(state.key)
        if history is None or history.ref.history_version != state.ref.history_version:
            return None
        if (
            history.ref.history_length != state.ref.history_length
            or history.ref.history_digest != state.ref.history_digest
        ):
            raise ValueError("user_kv history changed without a new history_version")
        return history

    def plan_prefill(self, state: UserKVSessionState, prompt_length: int) -> None:
        history = self._matching_history(state)
        source = (
            history if state.ref.operation == "reuse" and not state.retry_cold_prefill else None
        )
        pages = min(len(source.blocks), (prompt_length - 1) // self.block_size) if source else 0
        computed = pages * self.block_size
        query = prompt_length - computed
        self.graph_policy.validate_prefill(query, prompt_length)
        state.epoch = self.epoch
        state.source = source if pages else None
        state.computed_tokens = computed

    def computed_blocks(self, state: UserKVSessionState) -> tuple[KVCacheBlocks, int, int]:
        if state.source is None:
            return self.manager.empty_kv_cache_blocks, 0, 0
        pages = state.computed_tokens // self.block_size
        blocks = self.manager.create_kv_cache_blocks((list(state.source.blocks[:pages]),))
        return blocks, state.computed_tokens, 0

    def record_hit(self, state: UserKVSessionState) -> None:
        if state.source is not None:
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
        state.pending = _History(state.ref, blocks)

    @staticmethod
    def _idle(history: _History) -> bool:
        return all(block.ref_cnt == 1 for block in history.blocks)

    def _remove(self, key: _UserKey) -> None:
        history = self._entries.pop(key)
        self._resident_blocks -= len(history.blocks)
        self.manager.block_pool.free_blocks(reversed(history.blocks))

    def evict_idle(self, source: _History | None = None) -> bool:
        """Reclaim one idle history, preferring non-hot entries over hot ones."""
        hot_victim: _UserKey | None = None
        for key, history in self._entries.items():
            if history is source or not self._idle(history):
                continue
            if not self.is_hot_user(key[2]):
                self._remove(key)
                return True
            if hot_victim is None:
                hot_victim = key
        if hot_victim is not None:
            self._remove(hot_victim)
            return True
        return False

    def prepare_cold_prefill_retry(self, state: UserKVSessionState, prompt_length: int) -> bool:
        """Reclaim an idle hit that pins extra pages after a failed native allocation."""
        if state.retry_cold_prefill:
            raise ValueError("user_kv could not reserve KV capacity on the cold Prefill retry")
        source = state.source
        if source is None or state.computed_tokens // self.block_size >= len(source.blocks):
            return False
        if self._entries.get(state.key) is not source or not self._idle(source):
            raise ValueError("user_kv cannot safely reclaim its history for a cold Prefill retry")
        self.graph_policy.validate_prefill(prompt_length, prompt_length)
        self._remove(state.key)
        state.source = None
        state.computed_tokens = 0
        state.retry_cold_prefill = True
        return True

    def publish(self, state: UserKVSessionState) -> bool:
        if state.epoch != self.epoch:
            return False
        pending = state.pending
        if pending is None:
            return False
        previous = self._entries.get(state.key)
        if previous is not None and previous.ref == pending.ref:
            self._release_pending(state)
            self._entries.move_to_end(state.key)
            return True
        if previous is not None and not self._idle(previous):
            return False
        users = len(self._entries) + int(previous is None)
        blocks = self._resident_blocks + len(pending.blocks)
        if previous is not None:
            blocks -= len(previous.blocks)
        victims = []
        for evict_hot in (False, True):
            if users <= self.max_users and blocks <= self.max_blocks:
                break
            for key, history in self._entries.items():
                if users <= self.max_users and blocks <= self.max_blocks:
                    break
                if key == state.key or not self._idle(history):
                    continue
                if self.is_hot_user(key[2]) != evict_hot:
                    continue
                victims.append(key)
                users -= 1
                blocks -= len(history.blocks)
        if users > self.max_users or blocks > self.max_blocks:
            return False
        for key in victims:
            self._remove(key)
        if previous is not None:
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
            self._pending_evictions.clear()
            self.epoch += 1
        return succeeded


def get_user_kv_cache(scheduler: Any) -> UserKVCache | None:
    return getattr(scheduler, "_gr_user_kv_cache", None)
