# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""User KV history validation and page references in the native block pool."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock

import msgspec
import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager

from tests.helpers.beam_requests import make_batch_request
from vllm_gr.config.models import UserKVConfig
from vllm_gr.user_kv import UserKVRef, history_token_digest
from vllm_gr.v1.core.user_kv_cache import UserKVCache, UserKVGraphPolicy

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.engine import EngineCoreRequest

    from vllm_gr.v1.core.user_kv_cache import UserKVSessionState

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _make_directory(
    hot_users: tuple[str, ...] | None = None,
    *,
    max_users: int = 1,
    max_blocks: int = 1,
    num_gpu_blocks: int = 8,
    graph_policy: UserKVGraphPolicy | None = None,
) -> tuple[UserKVCache, SimpleNamespace]:
    empty = KVCacheBlocks(([],))
    manager = SimpleNamespace(
        block_pool=BlockPool(num_gpu_blocks=num_gpu_blocks, enable_caching=True, hash_block_size=2),
        empty_kv_cache_blocks=empty,
        create_kv_cache_blocks=KVCacheBlocks,
        live_blocks=empty,
    )
    manager.get_blocks = lambda _: manager.live_blocks
    cache = UserKVCache(
        cast(KVCacheManager, manager),
        UserKVConfig(True, "test", max_users, max_blocks, hot_users=hot_users),
        2,
        Mock(spec=UserKVGraphPolicy) if graph_policy is None else graph_policy,
    )
    return cache, manager


class _BoundsGraphPolicy:
    def __init__(self, prefill_bounds: dict[int, int]) -> None:
        self.prefill_bounds = prefill_bounds

    def validate_decode_width(self, width: int) -> None:
        pass

    def validate_prefill(self, query_tokens: int, kv_tokens: int) -> None:
        if self.prefill_bounds.get(query_tokens, 0) < kv_tokens:
            raise ValueError(
                f"user_kv requires an exact TND Prefill capture for Q={query_tokens}, "
                f"KV={kv_tokens}"
            )


@pytest.fixture
def directory() -> tuple[UserKVCache, SimpleNamespace]:
    return _make_directory()


def _stage_history(
    cache: UserKVCache,
    manager: SimpleNamespace,
    request: EngineCoreRequest,
    ref: UserKVRef,
    blocks: list[KVCacheBlock],
) -> UserKVSessionState:
    manager.live_blocks = KVCacheBlocks((blocks,))
    state = cache.admit(request, ref.to_wire(), 4)
    assert state is not None
    assert request.prompt_token_ids is not None
    cache.plan_prefill(state, len(request.prompt_token_ids))
    cache.stage(state, request.request_id, tuple(block.block_id for block in blocks))
    return state


def test_user_kv_validates_full_history_and_pins_complete_pages(
    directory: tuple[UserKVCache, SimpleNamespace],
) -> None:
    cache, manager = directory
    pool = manager.block_pool
    history, tail = pool.get_new_blocks(2)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2, 3])
    bad = UserKVRef("a", "v1", 3, "0" * 64, "populate")
    with pytest.raises(ValueError, match="history_digest"):
        cache.admit(request, bad.to_wire(), 4)

    populate = UserKVRef("a", "v1", 3, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history, tail])
    cache.release(state)
    assert state.pending is None
    assert (history.ref_cnt, tail.ref_cnt) == (1, 1)
    reuse = UserKVRef("a", "v1", 3, digest, "reuse")
    query = cache.admit(request, reuse.to_wire(), 4)
    assert query is not None
    cache.plan_prefill(query, 3)
    assert cache.computed_blocks(query) == (manager.empty_kv_cache_blocks, 0, 0)

    cache.stage(state, request.request_id, (history.block_id, tail.block_id))
    pool.free_blocks((history, tail))
    assert (history.ref_cnt, tail.ref_cnt) == (1, 0)
    assert cache.publish(state)
    cache.release(state)
    cache.plan_prefill(query, 3)
    blocks, computed, boundary = cache.computed_blocks(query)
    assert (blocks.blocks, computed, boundary) == (([history],), 2, 0)

    different_tail = msgspec.structs.replace(request, prompt_token_ids=[1, 2, 4])
    changed = UserKVRef("a", "v1", 3, history_token_digest([1, 2, 4]), "reuse")
    with pytest.raises(ValueError, match="without a new history_version"):
        cache.admit(different_tail, changed.to_wire(), 4)


def test_user_kv_duplicate_publish_releases_its_pin_and_capacity_evicts_idle_history(
    directory: tuple[UserKVCache, SimpleNamespace],
) -> None:
    cache, manager = directory
    pool = manager.block_pool
    history, duplicate, other = pool.get_new_blocks(3)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2, 3])
    populate = UserKVRef("a", "v1", 3, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history])
    pool.free_blocks((history,))
    assert cache.publish(state)

    duplicate_state = _stage_history(cache, manager, request, populate, [duplicate])
    pool.free_blocks((duplicate,))
    assert (history.ref_cnt, duplicate.ref_cnt) == (1, 1)
    assert cache.publish(duplicate_state)
    assert duplicate_state.pending is None
    assert (history.ref_cnt, duplicate.ref_cnt) == (1, 0)
    cache.release(duplicate_state)
    assert (history.ref_cnt, duplicate.ref_cnt) == (1, 0)

    reuse = UserKVRef("a", "v1", 3, digest, "reuse")
    query = cache.admit(request, reuse.to_wire(), 4)
    assert query is not None
    cache.plan_prefill(query, 3)
    assert query.source is not None
    assert not cache.evict_idle(query.source)

    other_ref = UserKVRef("b", "v1", 3, digest, "populate")
    other_state = _stage_history(cache, manager, request, other_ref, [other])
    pool.free_blocks((other,))
    assert cache.publish(other_state)
    assert (history.ref_cnt, other.ref_cnt) == (0, 1)
    cache.plan_prefill(query, 3)
    assert cache.computed_blocks(query) == (manager.empty_kv_cache_blocks, 0, 0)


def test_user_kv_reset_restores_pins_on_native_failure(
    directory: tuple[UserKVCache, SimpleNamespace],
) -> None:
    cache, manager = directory
    pool = manager.block_pool
    (history,) = pool.get_new_blocks(1)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    populate = UserKVRef("a", "v1", 2, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history])
    pool.free_blocks((history,))
    assert cache.publish(state)

    native_calls = []
    outcomes = Mock(side_effect=[False, RuntimeError("native reset failed"), True])

    def native_reset() -> bool:
        native_calls.append(history.ref_cnt)
        if outcomes():
            return bool(pool.reset_prefix_cache())
        return False

    ordinary = pool.get_new_blocks(1)
    assert not cache.reset(native_reset)
    pool.free_blocks(ordinary)
    pool.touch((history,))
    assert not cache.reset(native_reset)
    pool.free_blocks((history,))
    assert native_calls == []

    assert not cache.reset(native_reset)
    assert cache.epoch == 0 and history.ref_cnt == 1
    with pytest.raises(RuntimeError, match="native reset failed"):
        cache.reset(native_reset)
    assert cache.epoch == 0 and history.ref_cnt == 1
    reuse = UserKVRef("a", "v1", 2, digest, "reuse")
    query = cache.admit(request, reuse.to_wire(), 4)
    assert query is not None
    cache.plan_prefill(query, 3)
    blocks, computed, boundary = cache.computed_blocks(query)
    assert (blocks.blocks, computed, boundary) == (([history],), 2, 0)

    assert cache.reset(native_reset)
    assert native_calls == [0, 0, 0]
    assert cache.epoch == 1 and history.ref_cnt == 0
    cache.plan_prefill(query, 3)
    assert cache.computed_blocks(query) == (manager.empty_kv_cache_blocks, 0, 0)


def test_user_kv_hot_policy_prefers_evicting_cold_histories() -> None:
    cache, manager = _make_directory(("a",), max_users=2, max_blocks=2)
    pool = manager.block_pool
    hot_history, cold_history, new_history = pool.get_new_blocks(3)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    for uid, block in (("a", hot_history), ("b", cold_history)):
        ref = UserKVRef(uid, "v1", 2, digest, "populate")
        state = _stage_history(cache, manager, request, ref, [block])
        pool.free_blocks((block,))
        assert cache.publish(state)

    ref = UserKVRef("c", "v1", 2, digest, "populate")
    state = _stage_history(cache, manager, request, ref, [new_history])
    pool.free_blocks((new_history,))
    assert cache.publish(state)
    assert (hot_history.ref_cnt, cold_history.ref_cnt, new_history.ref_cnt) == (1, 0, 1)

    for uid, expected in (("a", 2), ("b", 0)):
        reuse = UserKVRef(uid, "v1", 2, digest, "reuse")
        query = cache.admit(request, reuse.to_wire(), 4)
        cache.plan_prefill(query, 3)
        assert cache.computed_blocks(query)[1] == expected
        cache.release(query)


def test_user_kv_evict_idle_prefers_non_hot_and_falls_back_to_hot() -> None:
    cache, manager = _make_directory(("a",), max_users=2, max_blocks=2)
    pool = manager.block_pool
    hot_history, cold_history = pool.get_new_blocks(2)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    for uid, block in (("a", hot_history), ("b", cold_history)):
        ref = UserKVRef(uid, "v1", 2, digest, "populate")
        state = _stage_history(cache, manager, request, ref, [block])
        pool.free_blocks((block,))
        assert cache.publish(state)

    assert cache.evict_idle()
    assert (hot_history.ref_cnt, cold_history.ref_cnt) == (1, 0)
    assert cache.evict_idle()
    assert hot_history.ref_cnt == 0
    assert not cache.evict_idle()


def test_user_kv_hot_policy_changes_apply_asynchronously_without_reclaiming_idle_history() -> None:
    cache, manager = _make_directory(("a",))
    pool = manager.block_pool
    (history,) = pool.get_new_blocks(1)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    populate = UserKVRef("a", "v1", 2, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history])
    pool.free_blocks((history,))
    assert cache.publish(state)

    cache.request_hot_users([])
    assert cache.hot_users == frozenset({"a"})
    assert cache.requested_hot_users == frozenset()
    assert cache.hot_user_count == 1
    assert cache.requested_hot_user_count == 0
    assert cache.has_pending_policy
    assert history.ref_cnt == 1

    cache.apply_residency_policy()
    assert cache.hot_user_count == 0
    assert cache.requested_hot_user_count == 0
    assert history.ref_cnt == 1
    assert not cache.has_pending_policy

    reuse = UserKVRef("a", "v1", 2, digest, "reuse")
    query = cache.admit(request, reuse.to_wire(), 4)
    cache.plan_prefill(query, 3)
    assert query.source is not None
    cache.release(query)

    cache.request_hot_users(None)
    assert cache.requested_hot_users is None
    assert cache.has_pending_policy
    cache.apply_residency_policy()
    assert cache.hot_users is None
    assert cache.hot_user_count is None
    assert history.ref_cnt == 1


def test_user_kv_runtime_demotion_and_repromotion_update_eviction_priority() -> None:
    cache, manager = _make_directory(("a", "b"), max_users=2, max_blocks=2)
    pool = manager.block_pool
    a_history, b_history = pool.get_new_blocks(2)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    for uid, block in (("a", a_history), ("b", b_history)):
        ref = UserKVRef(uid, "v1", 2, digest, "populate")
        state = _stage_history(cache, manager, request, ref, [block])
        pool.free_blocks((block,))
        assert cache.publish(state)

    cache.request_hot_users(["b"])
    cache.apply_residency_policy()
    assert not cache.is_hot_user("a")
    assert cache.is_hot_user("b")
    assert (a_history.ref_cnt, b_history.ref_cnt) == (1, 1)

    cache.request_hot_user_update(add=["a"], remove=[])
    cache.apply_residency_policy()
    assert cache.is_hot_user("a")
    assert (a_history.ref_cnt, b_history.ref_cnt) == (1, 1)

    cache.request_hot_users(["b"])
    cache.apply_residency_policy()
    assert not cache.is_hot_user("a")
    assert cache.evict_idle()
    assert (a_history.ref_cnt, b_history.ref_cnt) == (0, 1)


def test_user_kv_hot_user_updates_validate_and_queue_relative_changes() -> None:
    cache, _ = _make_directory(("a",))
    cache.request_hot_user_update(add=["b"], remove=["a"])
    assert cache.requested_hot_users == frozenset({"b"})
    with pytest.raises(ValueError, match="same hot-user update"):
        cache.request_hot_user_update(add=["x"], remove=["x"])
    with pytest.raises(ValueError, match="list of nonempty user IDs"):
        cache.request_hot_user_update(add=None, remove=[])
    assert cache.requested_hot_users == frozenset({"b"})

    disabled, _ = _make_directory(None)
    disabled.request_hot_user_update(add=["a"], remove=[])
    assert disabled.requested_hot_users == frozenset({"a"})
    disabled.request_hot_user_update(add=["b"], remove=[])
    assert disabled.requested_hot_users == frozenset({"a", "b"})


def test_user_kv_should_auto_retain_only_hot_reuse_misses() -> None:
    cache, manager = _make_directory(("a",))
    pool = manager.block_pool
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    hot_ref = UserKVRef("a", "v1", 2, digest, "reuse")
    cold_ref = UserKVRef("b", "v1", 2, digest, "reuse")
    hot = cache.admit(request, hot_ref.to_wire(), 4)
    cache.plan_prefill(hot, 3)
    assert cache.should_auto_retain(hot)
    cold = cache.admit(request, cold_ref.to_wire(), 4)
    cache.plan_prefill(cold, 3)
    assert not cache.should_auto_retain(cold)

    (history,) = pool.get_new_blocks(1)
    populate = UserKVRef("a", "v1", 2, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history])
    pool.free_blocks((history,))
    assert cache.publish(state)
    hit = cache.admit(request, hot_ref.to_wire(), 4)
    cache.plan_prefill(hit, 3)
    assert hit.source is not None
    assert not cache.should_auto_retain(hit)


def test_user_kv_auto_retain_falls_back_to_full_prefill_without_suffix_capture() -> None:
    policy = _BoundsGraphPolicy({3: 3})
    cache, manager = _make_directory(("a",), graph_policy=policy)
    pool = manager.block_pool
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    reuse = UserKVRef("a", "v1", 2, digest, "reuse")

    (history,) = pool.get_new_blocks(1)
    state = _stage_history(cache, manager, request, reuse, [history])
    assert state.source is None
    assert cache.should_auto_retain(state)
    state.auto_retain = True
    pool.free_blocks((history,))
    assert cache.publish(state)

    second = cache.admit(request, reuse.to_wire(), 4)
    cache.plan_prefill(second, 3)
    assert second.source is None
    assert second.computed_tokens == 0
    assert not cache.should_auto_retain(second)

    policy.prefill_bounds[1] = 3
    third = cache.admit(request, reuse.to_wire(), 4)
    cache.plan_prefill(third, 3)
    assert third.source is not None
    assert third.computed_tokens == 2


def test_user_kv_explicit_populate_still_requires_its_suffix_capture() -> None:
    cache, manager = _make_directory(("a",), graph_policy=_BoundsGraphPolicy({3: 3}))
    pool = manager.block_pool
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    populate = UserKVRef("a", "v1", 2, digest, "populate")

    (history,) = pool.get_new_blocks(1)
    state = _stage_history(cache, manager, request, populate, [history])
    pool.free_blocks((history,))
    assert cache.publish(state)

    reuse = UserKVRef("a", "v1", 2, digest, "reuse")
    hit = cache.admit(request, reuse.to_wire(), 4)
    with pytest.raises(ValueError, match="Q=1, KV=3"):
        cache.plan_prefill(hit, 3)


def test_user_kv_auto_retain_does_not_replace_a_resident_version() -> None:
    cache, manager = _make_directory(("a",), max_users=2, max_blocks=2)
    pool = manager.block_pool
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    populate = UserKVRef("a", "v2", 2, digest, "populate")

    (version_two,) = pool.get_new_blocks(1)
    state = _stage_history(cache, manager, request, populate, [version_two])
    pool.free_blocks((version_two,))
    assert cache.publish(state)

    late_reuse = UserKVRef("a", "v1", 2, digest, "reuse")
    miss = cache.admit(request, late_reuse.to_wire(), 4)
    cache.plan_prefill(miss, 3)
    assert miss.source is None
    assert not cache.should_auto_retain(miss)

    (late_block,) = pool.get_new_blocks(1)
    staged = _stage_history(cache, manager, request, late_reuse, [late_block])
    staged.auto_retain = True
    pool.free_blocks((late_block,))
    assert not cache.publish(staged)
    cache.release(staged)

    hit = cache.admit(request, UserKVRef("a", "v2", 2, digest, "reuse").to_wire(), 4)
    cache.plan_prefill(hit, 3)
    assert hit.source is not None
    assert hit.computed_tokens == 2
    assert next(iter(cache._entries.values())).ref.history_version == "v2"


def test_user_kv_hot_eviction_does_not_rescan_directory_for_each_victim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_count = 4096
    users = tuple(f"user-{index}" for index in range(user_count))
    cache, manager = _make_directory(
        users,
        max_users=user_count,
        max_blocks=user_count,
        num_gpu_blocks=user_count,
    )
    pool = manager.block_pool
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    for uid in users:
        (block,) = pool.get_new_blocks(1)
        state = _stage_history(
            cache, manager, request, UserKVRef(uid, "v1", 2, digest, "populate"), [block]
        )
        pool.free_blocks((block,))
        assert cache.publish(state)

    calls = 0
    original_idle = cache._idle

    def counted_idle(history: Any) -> bool:
        nonlocal calls
        calls += 1
        return original_idle(history)

    monkeypatch.setattr(cache, "_idle", counted_idle)
    for _ in range(64):
        assert cache.evict_idle()
    assert calls == 64

    borrowed_key = next(iter(cache._hot_keys))
    borrowed = cache._entries[borrowed_key]
    pool.touch(borrowed.blocks)
    calls = 0
    assert cache.evict_idle()
    assert calls == 2
    assert borrowed_key in cache._entries
    assert borrowed.blocks[0].ref_cnt == 2

    source_key = list(cache._hot_keys)[1]
    source = cache._entries[source_key]
    calls = 0
    assert cache.evict_idle(source)
    assert calls == 2
    assert source_key in cache._entries
    assert source.blocks[0].ref_cnt == 1
