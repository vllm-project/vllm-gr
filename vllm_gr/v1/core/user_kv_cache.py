# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""EngineCore-owned history pages in the native KV arena."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

from vllm.utils.math_utils import cdiv, round_down

from vllm_gr.user_kv import UserKVRef, history_token_digest
from vllm_gr.v1.core import native_kv_adapter

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.engine import EngineCoreRequest

    from vllm_gr.config.models import UserKVConfig
    from vllm_gr.v1.beam.batch_contracts import BeamBatchParams

_UserKey = tuple[str, str | None, str]


class UserKVAdmissionPolicy(Protocol):
    """Validate a managed request before registration and its actual Prefill shape."""

    def validate_beam_params(self, params: BeamBatchParams) -> None: ...

    def validate_prefill(self, query_tokens: int, kv_tokens: int) -> None: ...


@dataclass(frozen=True, slots=True)
class HistoryLayout:
    """Native cache groups that hold a history, and the token grid where it can end.

    A dense model has no state groups, and its histories end at page boundaries.
    """

    attention_group_id: int
    state_group_ids: tuple[int, ...]
    alignment: int


@dataclass(frozen=True, slots=True)
class _History:
    ref: UserKVRef
    # Attention pages. A hybrid history can end inside its last page.
    pages: tuple[KVCacheBlock, ...]
    # One recurrent state per state group, taken after exactly ``tokens`` tokens.
    states: tuple[KVCacheBlock, ...]
    tokens: int

    @property
    def blocks(self) -> tuple[KVCacheBlock, ...]:
        return self.pages + self.states

    def covers(self, ref: UserKVRef, tokens: int) -> bool:
        return self.ref == ref and self.tokens >= tokens


class UserKVSelection(NamedTuple):
    """A directory lookup for one attempt. It owns no block references."""

    epoch: int
    source: _History | None
    computed_tokens: int
    checkpoint_tokens: int


@dataclass(slots=True)
class UserKVSessionState:
    ref: UserKVRef
    key: _UserKey
    saved_tokens: int = 0
    epoch: int | None = None
    computed_tokens: int = 0
    source: _History | None = None
    pending: _History | None = None
    checkpoints: tuple[KVCacheBlock, ...] = ()
    retry_cold_prefill: bool = False
    # Session-owned pin on a published snapshot until the Worker retires.
    retained: _History | None = None

    def commit_prefill(self, selection: UserKVSelection) -> None:
        """Record the prefix actually adopted by native allocation."""
        self.epoch = selection.epoch
        self.source = selection.source
        self.computed_tokens = selection.computed_tokens


class UserKVCache:
    """Keep one published history version per user and account for its pins."""

    def __init__(
        self,
        manager: KVCacheManager,
        config: UserKVConfig,
        block_size: int,
        admission_policy: UserKVAdmissionPolicy,
        layout: HistoryLayout | None = None,
    ) -> None:
        assert config.namespace is not None and config.max_users and config.max_blocks
        self.manager = manager
        self.namespace = config.namespace
        self.max_users = config.max_users
        self.max_blocks = config.max_blocks
        self.block_size = block_size
        self.admission_policy = admission_policy
        self.layout = layout or HistoryLayout(0, (), block_size)
        self.epoch = 0
        self._entries: OrderedDict[_UserKey, _History] = OrderedDict()
        self._resident_blocks = 0

    def admit(self, request: EngineCoreRequest, data: object) -> UserKVSessionState:
        ref = UserKVRef.from_wire(data)
        tokens = request.prompt_token_ids
        if tokens is None or ref.history_length > len(tokens):
            raise ValueError("user_kv history_length exceeds the real token prompt")
        if history_token_digest(tokens[: ref.history_length]) != ref.history_digest:
            raise ValueError("user_kv history_digest does not match the real token prompt")
        saved = 0
        if ref.operation == "populate":
            states = len(self.layout.state_group_ids)
            # Native Prefill exports a state only from strictly inside its token range.
            end = min(ref.history_length, len(tokens) - 1) if states else ref.history_length
            saved = round_down(end, self.layout.alignment)
            if saved == 0 or cdiv(saved, self.block_size) + states > self.max_blocks:
                raise ValueError(
                    "user_kv populate requires a complete history page or state checkpoint "
                    "within its budget"
                )
        state = UserKVSessionState(ref, (self.namespace, request.cache_salt, ref.uid), saved)
        self._matching_history(state)
        return state

    def _reusable_tokens(self, history: _History, prompt_length: int) -> int:
        if not history.states:
            return min(history.tokens, round_down(prompt_length - 1, self.block_size))
        # A recurrent state fits only its own position, and native GDN runs a
        # one-token suffix as Decode, whose kernels differ from Prefill.
        return history.tokens if prompt_length - history.tokens >= 2 else 0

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

    def plan_prefill(self, state: UserKVSessionState, prompt_length: int) -> UserKVSelection:
        history = self._matching_history(state)
        source = (
            history if state.ref.operation == "reuse" and not state.retry_cold_prefill else None
        )
        computed = self._reusable_tokens(source, prompt_length) if source else 0
        query = prompt_length - computed
        self.admission_policy.validate_prefill(query, prompt_length)
        return UserKVSelection(
            self.epoch, source if computed else None, computed, state.saved_tokens
        )

    def computed_blocks(self, selection: UserKVSelection) -> tuple[tuple[KVCacheBlock, ...], ...]:
        source = selection.source
        if source is None:
            return ()
        pages = source.pages[: cdiv(selection.computed_tokens, self.block_size)]
        return native_kv_adapter.history_blocks(
            self.manager, self.layout.attention_group_id, pages, source.states
        )

    def is_current(self, state: UserKVSessionState, selection: UserKVSelection) -> bool:
        """A fresh epoch or a replaced history invalidates an outstanding attempt."""
        return (
            selection.epoch == self.epoch
            and selection.checkpoint_tokens == state.saved_tokens
            and (selection.source is None or self._entries.get(state.key) is selection.source)
        )

    def retain_if_covered(self, state: UserKVSessionState, selection: UserKVSelection) -> bool:
        """Pin the history that publish() would keep after normal allocation."""
        assert state.ref.operation == "populate"
        assert state.retained is None and state.source is None and not state.checkpoints
        history = self._entries.get(state.key)
        if (
            selection.epoch != self.epoch
            or history is None
            or not history.covers(state.ref, state.saved_tokens)
        ):
            return False
        self.manager.block_pool.touch(history.blocks)
        state.retained = history
        return True

    def record_hit(self, state: UserKVSessionState) -> None:
        if state.source is not None:
            self._entries.move_to_end(state.key)

    def stage(
        self, state: UserKVSessionState, request_id: str, dispatched_ids: tuple[int, ...]
    ) -> None:
        if state.retained is not None:
            return
        pages = cdiv(state.saved_tokens, self.block_size)
        groups = self.manager.get_blocks(request_id).blocks
        blocks = tuple(groups[self.layout.attention_group_id][:pages])
        states = state.checkpoints
        if (
            state.epoch != self.epoch
            or len(states) != len(self.layout.state_group_ids)
            or len(blocks) != pages
            or any(block.is_null or block.ref_cnt < 1 for block in blocks + states)
            or tuple(block.block_id for block in blocks) != dispatched_ids[:pages]
        ):
            raise ValueError("user_kv Prefill receipt does not match the live history pages")
        self.manager.block_pool.touch(blocks)
        # The pending history takes over the reference to its state checkpoints.
        state.checkpoints = ()
        state.pending = _History(state.ref, blocks, states, state.saved_tokens)

    @staticmethod
    def _idle(history: _History) -> bool:
        return all(block.ref_cnt == 1 for block in history.blocks)

    def _remove(self, key: _UserKey) -> None:
        history = self._entries.pop(key)
        self._resident_blocks -= len(history.blocks)
        self.manager.block_pool.free_blocks(reversed(history.blocks))

    def evict_idle(self, source: _History | None = None) -> bool:
        for key, history in self._entries.items():
            if history is not source and self._idle(history):
                self._remove(key)
                return True
        return False

    def can_reclaim_source(self, state: UserKVSessionState, selection: UserKVSelection) -> bool:
        source = selection.source
        return source is not None and self.is_current(state, selection) and self._idle(source)

    def prepare_cold_prefill_retry(
        self,
        state: UserKVSessionState,
        selection: UserKVSelection,
        prompt_length: int,
        *,
        hit_exceeds_capacity: bool = False,
    ) -> bool:
        """Reclaim an idle hit that pins extra pages after a failed native allocation.

        A fully used hit normally waits for other blocks to become free. Set
        ``hit_exceeds_capacity`` if it cannot fit even in an empty pool.
        """
        if state.retry_cold_prefill:
            raise ValueError("user_kv could not reserve KV capacity on the cold Prefill retry")
        source = selection.source
        if source is None or (
            selection.computed_tokens >= source.tokens and not hit_exceeds_capacity
        ):
            return False
        if not self.can_reclaim_source(state, selection):
            raise ValueError("user_kv cannot safely reclaim its history for a cold Prefill retry")
        self.admission_policy.validate_prefill(prompt_length, prompt_length)
        self._remove(state.key)
        state.retry_cold_prefill = True
        return True

    def publish(self, state: UserKVSessionState) -> bool:
        if state.epoch != self.epoch:
            return False
        previous = self._entries.get(state.key)
        if state.retained is not None:
            if previous is not state.retained:
                return False
            self._entries.move_to_end(state.key)
            return True
        pending = state.pending
        if pending is None:
            return False
        if previous is not None and previous.covers(pending.ref, pending.tokens):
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
        for key, history in self._entries.items():
            if users <= self.max_users and blocks <= self.max_blocks:
                break
            if history is not previous and self._idle(history):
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
        if state.retained is not None:
            self.manager.block_pool.free_blocks(reversed(state.retained.blocks))
            state.retained = None
        if state.checkpoints:
            self.manager.block_pool.free_blocks(state.checkpoints)
            state.checkpoints = ()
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
            self.epoch += 1
        return succeeded


def get_user_kv_cache(scheduler: Any) -> UserKVCache | None:
    return getattr(scheduler, "_gr_user_kv_cache", None)
