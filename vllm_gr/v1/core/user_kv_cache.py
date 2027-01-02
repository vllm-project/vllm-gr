# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""EngineCore-owned history pages in the native KV arena."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol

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


class CheckpointPlan(NamedTuple):
    """Committed Prefill action. All GDN groups export at the same token boundary.

    Destinations are (group ID, block ID) pairs, independent of the live pins.
    Dense histories only stage attention pages.
    """

    action: Literal["export", "retain", "reuse", "pages"]
    request_id: str
    offset: int
    destinations: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class ReservedCheckpoints:
    """Session references to detached GDN blocks before Prefill completes."""

    blocks: tuple[KVCacheBlock, ...]


@dataclass(frozen=True, slots=True)
class StagedHistory:
    """A new snapshot awaiting successful Worker retirement."""

    history: _History


@dataclass(frozen=True, slots=True)
class RetainedHistory:
    """A temporary pin on a snapshot already owned by the directory."""

    history: _History


@dataclass(slots=True)
class UserKVSessionState:
    ref: UserKVRef
    key: _UserKey
    saved_tokens: int = 0
    epoch: int | None = None
    computed_tokens: int = 0
    source: _History | None = None
    checkpoint_plan: CheckpointPlan | None = None
    retry_cold_prefill: bool = False
    # The lookup and immutable plan never own references.
    pins: ReservedCheckpoints | StagedHistory | RetainedHistory | None = None
    retention_error: bool = False

    @property
    def checkpoints(self) -> tuple[KVCacheBlock, ...]:
        return self.pins.blocks if isinstance(self.pins, ReservedCheckpoints) else ()

    @property
    def retained(self) -> _History | None:
        return self.pins.history if isinstance(self.pins, RetainedHistory) else None

    @property
    def pending(self) -> _History | None:
        return self.pins.history if isinstance(self.pins, StagedHistory) else None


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

    def commit_prefill(
        self,
        state: UserKVSessionState,
        selection: UserKVSelection,
        request_id: str,
        checkpoint_groups: tuple[int, ...],
    ) -> None:
        """Choose the action once, after native allocation and its last eviction."""
        assert state.checkpoint_plan is None and state.pins is None
        offset = selection.checkpoint_tokens
        if state.ref.operation == "reuse":
            plan = CheckpointPlan("reuse", request_id, 0)
        elif not checkpoint_groups:
            plan = CheckpointPlan("pages", request_id, offset)
        else:
            history = self._entries.get(state.key)
            if history is not None and history.covers(state.ref, offset):
                self.manager.block_pool.touch(history.blocks)
                state.pins = RetainedHistory(history)
                plan = CheckpointPlan("retain", request_id, offset)
            else:
                blocks = native_kv_adapter.reserve_checkpoints(
                    self.manager, request_id, checkpoint_groups, offset
                )
                state.pins = ReservedCheckpoints(blocks)
                targets = tuple(
                    (group, block.block_id)
                    for group, block in zip(checkpoint_groups, blocks, strict=True)
                )
                plan = CheckpointPlan("export", request_id, offset, targets)
        state.epoch = selection.epoch
        state.source = selection.source
        state.computed_tokens = selection.computed_tokens
        state.checkpoint_plan = plan

    def record_hit(self, state: UserKVSessionState) -> None:
        if state.source is not None:
            self._entries.move_to_end(state.key)

    def stage(
        self, state: UserKVSessionState, request_id: str, dispatched_ids: tuple[int, ...]
    ) -> None:
        plan = state.checkpoint_plan
        if plan is None or request_id != plan.request_id or state.retention_error:
            raise ValueError("user_kv Prefill receipt does not match the committed request")
        if plan.action in ("retain", "reuse"):
            return
        pages = cdiv(plan.offset, self.block_size)
        groups = self.manager.get_blocks(request_id).blocks
        blocks = tuple(groups[self.layout.attention_group_id][:pages])
        states = state.checkpoints
        if (
            (plan.action == "export" and not isinstance(state.pins, ReservedCheckpoints))
            or (plan.action == "pages" and state.pins is not None)
            or state.epoch != self.epoch
            or len(states) != len(plan.destinations)
            or any(
                block.block_id != destination
                for block, (_, destination) in zip(states, plan.destinations, strict=True)
            )
            or len(blocks) != pages
            or any(block.is_null or block.ref_cnt < 1 for block in blocks + states)
            or tuple(block.block_id for block in blocks) != dispatched_ids[:pages]
        ):
            raise ValueError("user_kv Prefill receipt does not match the live history pages")
        self.manager.block_pool.touch(blocks)
        # Only the attention pages need a new pin. Move the existing state pins.
        state.pins = StagedHistory(_History(state.ref, blocks, states, plan.offset))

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

    def prepare_cold_prefill_retry(
        self,
        state: UserKVSessionState,
        selection: UserKVSelection,
        prompt_length: int,
    ) -> bool:
        """Return False if the selected history is absent, stale or still borrowed."""
        source = selection.source
        if source is None or not self.is_current(state, selection) or not self._idle(source):
            return False
        self.admission_policy.validate_prefill(prompt_length, prompt_length)
        self._remove(state.key)
        state.retry_cold_prefill = True
        return True

    def publish(self, state: UserKVSessionState) -> bool:
        plan = state.checkpoint_plan
        if state.epoch != self.epoch or plan is None or state.retention_error:
            return False
        previous = self._entries.get(state.key)
        if plan.action == "retain":
            if previous is None or previous is not state.retained:
                return False
            self._entries.move_to_end(state.key)
            return True
        pending = state.pending
        if plan.action not in ("pages", "export") or pending is None:
            return False
        if previous is not None and previous.covers(pending.ref, pending.tokens):
            self._release_pins(state)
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
        # The directory now owns the snapshot, including its page and state pins.
        state.pins = None
        return True

    def _release_pins(self, state: UserKVSessionState) -> None:
        pins = state.pins
        if isinstance(pins, ReservedCheckpoints):
            self.manager.block_pool.free_blocks(pins.blocks)
        elif pins is not None:
            self.manager.block_pool.free_blocks(reversed(pins.history.blocks))
        state.pins = None

    def release(self, state: UserKVSessionState) -> None:
        self._release_pins(state)
        state.source = None
        state.checkpoint_plan = None
        state.retention_error = False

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
