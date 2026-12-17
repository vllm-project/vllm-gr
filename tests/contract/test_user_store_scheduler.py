# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-call"

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.outputs import KVConnectorOutput

from vllm_gr.user_kv import UserKVRef
from vllm_gr.v1.core.sched.beam_async_scheduler import (
    _first_prefill_cache_pins,
    _plan_user_store_prefill,
    _PrefillBudgetExceeded,
    gr_admission,
)
from vllm_gr.v1.core.sched.beam_session import GRResourceStatus, GRSessionStatus
from vllm_gr.v1.core.user_kv_cache import UserKVSessionState
from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
    SnapshotKey,
    SnapshotLoadPlan,
    SnapshotManifest,
    SnapshotReceipt,
    SnapshotSavePlan,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.scheduler import (
    UserStoreScheduler,
    UserStoreWorkerMetadata,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.store import SnapshotCatalog

if TYPE_CHECKING:
    from typing import Literal

    from vllm_gr.v1.core.sched.beam_session import GRSessionState
    from vllm_gr.v1.core.user_kv_cache import UserKVCache

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_KEY = SnapshotKey("test", "salt", "user", "v1", 128, "a" * 64)


def _manifest(generation: str) -> SnapshotManifest:
    return SnapshotManifest(_KEY, generation, 128, 128, "layout", (32,), ("a" * 64,))


def _prepare_restore(scheduler: UserStoreScheduler, request: object) -> None:
    assert scheduler.catalog.commit(_manifest("original"), 0)
    assert scheduler.prepare_restore("request", _KEY, 129, 128) == 128
    scheduler.bind_restore_plan("request", request, 128, (8, 9))


def _output(*receipts: SnapshotReceipt) -> KVConnectorOutput:
    return KVConnectorOutput(kv_connector_worker_meta=UserStoreWorkerMetadata(receipts))


def _load_receipt(plan: SnapshotLoadPlan, operation_id: str) -> SnapshotReceipt:
    return SnapshotReceipt(
        plan.request_id, operation_id, plan.manifest.generation, "load", plan.block_ids, True
    )


def _receive(plan: SnapshotLoadPlan, operation_id: str) -> KVConnectorOutput:
    return _output(_load_receipt(plan, operation_id))


def _save_receipt(plan: SnapshotSavePlan) -> SnapshotReceipt:
    return SnapshotReceipt(
        plan.request_id,
        plan.operation_id,
        plan.generation,
        "save",
        plan.block_ids,
        True,
        _manifest(plan.generation),
    )


def _prefill_scheduler(store: UserStoreScheduler) -> SimpleNamespace:
    request = SimpleNamespace(request_id="request", num_prompt_tokens=256)
    blocks = SimpleNamespace(blocks=([],))
    pool = SimpleNamespace(
        num_gpu_blocks=4,
        get_num_free_blocks=lambda: 3 - len(blocks.blocks[0]),
        touch=lambda _: None,
        free_blocks=lambda _: None,
    )
    manager = SimpleNamespace(
        num_kv_cache_groups=1,
        block_pool=pool,
        watermark_blocks=0,
        allocate_slots=lambda *_: None,
        get_blocks=lambda _: blocks,
    )
    owner = SimpleNamespace(
        session_id="request",
        request_ids=("request",),
        max_decode_steps=1,
        status=GRSessionStatus.WAITING,
        resource_status=GRResourceStatus.RUNNING,
        issued_stages=0,
        _in_flight_dispatches=set(),
        user_kv=SimpleNamespace(computed_tokens=0, source=None),
    )
    return SimpleNamespace(
        block_size=128,
        connector=SimpleNamespace(user_store_scheduler=store),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=256),
        kv_cache_manager=manager,
        max_num_scheduled_tokens=128,
        max_num_active_reqs=1,
        pause_state=PauseState.UNPAUSED,
        requests={"request": request},
        waiting=[],
        kv_holding_waiting=[request],
        async_kv_waiting=[],
        running=[],
        _gr_v1_sessions={"request": owner},
        _gr_owner="request",
        _gr_user_kv_cache=SimpleNamespace(
            computed_blocks=lambda _: (SimpleNamespace(blocks=([],)), 0, 0),
            evict_idle=lambda _: False,
        ),
    )


def _restore_admission_scheduler(store: UserStoreScheduler) -> SimpleNamespace:
    scheduler = _prefill_scheduler(store)
    request = scheduler.requests["request"]
    request.num_computed_tokens = 0
    request.skip_reading_external_kv = False
    request.priority = 10
    request.arrival_time = 1.0
    scheduler.waiting = [request]
    scheduler.kv_holding_waiting = []
    owner = scheduler._gr_v1_sessions["request"]
    owner.request = SimpleNamespace(items=(SimpleNamespace(request=request),))
    owner.worker_resources_allocated = False
    owner.user_kv = UserKVSessionState(
        UserKVRef(_KEY.uid, _KEY.history_version, 128, _KEY.history_digest, "reuse"),
        (_KEY.namespace, _KEY.cache_salt, _KEY.uid),
    )
    scheduler.kv_cache_manager.get_computed_blocks = lambda *_: (None, 0, 0)
    scheduler.kv_cache_manager.prefix_cache_lookup_enabled = lambda _: False
    cache = scheduler._gr_user_kv_cache
    cache.block_size = 128
    cache.plan_prefill = lambda state, _length, *, external_tokens, validate_graph: setattr(
        state, "computed_tokens", external_tokens
    )
    cache.prepare_cold_prefill_retry = lambda *_: False  # External plans have no idle local source.
    cache.graph_policy = SimpleNamespace(validate_prefill=lambda *_: None)
    assert store.catalog.commit(_manifest("original"), 0)
    return scheduler


@pytest.mark.parametrize("raw_apc_tokens", [0, 128])
@pytest.mark.parametrize("skip_external", [False, True])
def test_prefill_plan_on_managed_miss_respects_external_skip(
    skip_external: bool, raw_apc_tokens: int
) -> None:
    store = UserStoreScheduler()
    assert store.catalog.commit(_manifest("original"), 0)
    scheduler = _prefill_scheduler(store)
    request = scheduler.requests["request"]
    request.num_computed_tokens = 0
    request.skip_reading_external_kv = skip_external
    state = UserKVSessionState(
        UserKVRef(_KEY.uid, _KEY.history_version, 128, _KEY.history_digest, "reuse"),
        (_KEY.namespace, _KEY.cache_salt, _KEY.uid),
    )
    queries: list[tuple[int, int]] = []
    cache = cast(
        "UserKVCache",
        SimpleNamespace(
            block_size=128,
            # Native APC can still match pages after managed history eviction.
            manager=SimpleNamespace(get_computed_blocks=lambda _: (None, raw_apc_tokens, 0)),
            graph_policy=SimpleNamespace(validate_prefill=lambda q, kv: queries.append((q, kv))),
            plan_prefill=lambda *args, **kwargs: None,
        ),
    )
    planned = _plan_user_store_prefill(scheduler, cache, state, request)
    assert planned == (0 if skip_external else 128)
    assert queries == [(256 - planned, 256)]
    assert store.matched_tokens("request", 0) == (planned, bool(planned))
    assert state.computed_tokens == 0


@pytest.mark.parametrize("limit", ["pages", "active_slots"])
def test_deferring_prefill_clears_candidate_before_priority_owner_switch(limit: str) -> None:
    store = UserStoreScheduler()
    scheduler = _restore_admission_scheduler(store)
    pool = scheduler.kv_cache_manager.block_pool
    free = pool.get_num_free_blocks
    if limit == "pages":
        pool.get_num_free_blocks = lambda: 2  # The first request needs three pages.
    else:
        scheduler.running.append(SimpleNamespace(request_id="running"))

    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 0
        assert store.matched_tokens("request", 0) == (0, False)
    assert not store.build_step_metadata().loads

    scheduler.running.clear()
    scheduler.scheduler_config.policy = "priority"
    successor = SimpleNamespace(
        request_id="successor", num_prompt_tokens=128, priority=0, arrival_time=2.0
    )
    scheduler.requests["successor"] = successor
    scheduler.waiting.append(successor)
    scheduler._gr_v1_sessions["successor"] = SimpleNamespace(
        session_id="successor",
        request_ids=("successor",),
        request=SimpleNamespace(items=(SimpleNamespace(request=successor),)),
        max_decode_steps=1,
        status=GRSessionStatus.WAITING,
        resource_status=GRResourceStatus.WAITING,
        issued_stages=0,
        _in_flight_dispatches=set(),
        user_kv=None,
    )
    with gr_admission(scheduler):
        assert scheduler._gr_owner == "successor"
        assert tuple(scheduler.waiting) == (successor,)
        assert store.matched_tokens("request", 0) == (0, False)

    # Model the succeeding owner's retirement and retry with full capacity.
    del scheduler._gr_v1_sessions["successor"]
    del scheduler.requests["successor"]
    scheduler.waiting.remove(successor)
    scheduler._gr_owner = None
    pool.get_num_free_blocks = free
    with gr_admission(scheduler):
        assert scheduler._gr_owner == "request"
        assert store.matched_tokens("request", 0) == (128, True)
        store.bind_restore_plan("request", scheduler.requests["request"], 128, (8, 9, 10))
    (plan,) = store.build_step_metadata().loads
    assert plan.block_ids == (8,)
    assert store.has_pending_restore("request")


@pytest.mark.parametrize("native_deferred", [False, True])
def test_unbound_restore_candidate_only_survives_if_native_defers_binding(
    native_deferred: bool,
) -> None:
    store = UserStoreScheduler()
    scheduler = _restore_admission_scheduler(store)
    scheduler.deferred_loads = {}
    request = scheduler.requests["request"]
    with gr_admission(scheduler):
        assert store.matched_tokens("request", 0) == (128, True)
        if native_deferred:
            # Native vLLM can hold the allocated destination behind a physical fence.
            scheduler.deferred_loads["request"] = (1, 128, 256, 128)

    if native_deferred:
        request.num_computed_tokens = 128
        with gr_admission(scheduler):
            assert scheduler.max_num_scheduled_tokens == 0
            assert store.matched_tokens("request", 0) == (128, True)
        assert store.matched_tokens("request", 0) == (128, True)
        scheduler.deferred_loads.pop("request")
        store.bind_restore_plan("request", request, 128, (8, 9, 10))
        assert store.has_pending_restore("request")
    else:
        assert store.matched_tokens("request", 0) == (0, False)
        assert not store.has_pending_restore("request")


@pytest.mark.parametrize("load_succeeds", [True, False])
def test_restore_prefill_budget_accounts_for_reserved_receive_pages(load_succeeds: bool) -> None:
    store = UserStoreScheduler()
    scheduler = _restore_admission_scheduler(store)
    request = scheduler.requests["request"]
    owner = cast("GRSessionState", scheduler._gr_v1_sessions["request"])
    cache = cast("UserKVCache", scheduler._gr_user_kv_cache)

    # A provisional hit fits the 128-token query budget and still needs the
    # entire native KV allocation, including the restored history page.
    planned = store.prepare_restore("request", _KEY, 256, 128)
    assert planned == 128
    pool = scheduler.kv_cache_manager.block_pool
    free = pool.get_num_free_blocks
    pool.get_num_free_blocks = lambda: 2
    assert _first_prefill_cache_pins(scheduler, owner, cache, planned) is None
    pool.get_num_free_blocks = free
    assert _first_prefill_cache_pins(scheduler, owner, cache, planned) == ()
    assert owner.user_kv is not None and owner.user_kv.computed_tokens == 0

    store.bind_restore_plan("request", request, 128, (8, 9, 10))
    (plan,) = store.build_step_metadata().loads
    scheduler.waiting.remove(request)
    scheduler.kv_holding_waiting.append(request)
    request.num_computed_tokens = 128
    scheduler.kv_cache_manager.get_blocks("request").blocks[0].extend(
        SimpleNamespace(block_id=block_id, is_null=False, ref_cnt=1) for block_id in (8, 9, 10)
    )

    # The native receive owns all three pages while the GR owner waits.
    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 0
        assert store.has_pending_restore("request")
    assert scheduler.max_num_scheduled_tokens == 128

    if not load_succeeds:
        assert store.invalidate_snapshot(_KEY.version_key)
    store.apply_transfer_receipts(
        store.filter_output(_receive(plan, plan.operation_id), scheduler.requests)
    )
    assert store.has_restore_state("request")
    # Model the native receive accounting before it resumes the held request.
    request.num_computed_tokens = store.ready_tokens("request")
    if not load_succeeds:
        with pytest.raises(_PrefillBudgetExceeded, match="needs 256 tokens"):
            _first_prefill_cache_pins(scheduler, owner, cache)
        scheduler.max_num_scheduled_tokens = 256
    assert _first_prefill_cache_pins(scheduler, owner, cache) == ()
    lookup = scheduler.kv_cache_manager.get_computed_blocks
    scheduler.pause_state = PauseState.PAUSED_ALL
    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 0
        assert owner.user_kv.computed_tokens == 0
    scheduler.pause_state = PauseState.PAUSED_NEW
    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == (128 if load_succeeds else 256)
        assert owner.user_kv.computed_tokens == (128 if load_succeeds else 0)
        # Only the failed receive needs managed local lookup for the cold retry.
        assert (scheduler.kv_cache_manager.get_computed_blocks is lookup) == load_succeeds
    store.finish_request("request")
    assert not store.has_restore_state("request")


def test_stale_receipts_do_not_reach_native_request_flags() -> None:
    scheduler = UserStoreScheduler()
    request = object()
    _prepare_restore(scheduler, request)
    queued = scheduler._queued_loads["request"]
    early = _receive(queued, queued.operation_id)
    assert not scheduler.filter_output(early, {"request": request}).finished_recving
    scheduler.apply_transfer_receipts(early)
    assert scheduler.has_pending_restore("request")
    (plan,) = scheduler.build_step_metadata().loads
    stale = _receive(plan, "wrong-operation")
    stale.finished_recving = {"request"}
    stale.failed_recving = {"request"}
    stale.invalid_block_ids = {8}
    filtered = scheduler.filter_output(stale, {"request": request})
    assert not filtered.finished_recving
    assert not filtered.failed_recving
    assert not filtered.invalid_block_ids

    valid = _receive(plan, plan.operation_id)
    assert not scheduler.filter_output(valid, {"request": object()}).finished_recving
    metadata = valid.kv_connector_worker_meta
    assert isinstance(metadata, UserStoreWorkerMetadata)
    (receipt,) = metadata.receipts
    for wrong in (replace(receipt, block_ids=(9,)), replace(receipt, generation="old")):
        output = _output(wrong)
        assert not scheduler.filter_output(output, {"request": request}).finished_recving
        assert scheduler.has_pending_restore("request")
    filtered = scheduler.filter_output(valid, {"request": request})
    assert filtered.finished_recving == {"request"}
    scheduler.apply_transfer_receipts(filtered)
    assert scheduler.ready_tokens("request") == 128


def test_cancelled_receive_drains_without_adopting() -> None:
    scheduler = UserStoreScheduler()
    request = object()
    _prepare_restore(scheduler, request)
    scheduler.cancel_request("request")
    assert scheduler.has_pending_restore("request")
    (plan,) = scheduler.build_step_metadata().loads
    result = scheduler.filter_output(_receive(plan, plan.operation_id), {"request": request})
    assert result.finished_recving == {"request"}
    scheduler.apply_transfer_receipts(result)
    assert scheduler.ready_tokens("request") == 0
    assert not scheduler.has_pending_work()


def test_invalidation_waits_for_receive_and_prevents_adoption() -> None:
    scheduler = UserStoreScheduler()
    request = object()
    _prepare_restore(scheduler, request)
    (plan,) = scheduler.build_step_metadata().loads
    assert scheduler.invalidate_snapshot(_KEY.version_key)
    assert not scheduler.build_step_metadata().discards
    result = scheduler.filter_output(_receive(plan, plan.operation_id), {"request": request})
    assert result.finished_recving == {"request"}
    assert result.failed_recving == {"request"}
    scheduler.apply_transfer_receipts(result)
    assert scheduler.ready_tokens("request") == 0
    (discard,) = scheduler.build_step_metadata().discards
    assert discard.generation == "original"


def test_invalidation_after_adoption_keeps_request_coverage() -> None:
    scheduler = UserStoreScheduler()
    request = object()
    _prepare_restore(scheduler, request)
    (plan,) = scheduler.build_step_metadata().loads
    result = scheduler.filter_output(_receive(plan, plan.operation_id), {"request": request})
    scheduler.apply_transfer_receipts(result)
    assert scheduler.ready_tokens("request") == 128

    assert scheduler.invalidate_snapshot(_KEY.version_key)
    assert scheduler.ready_tokens("request") == 128
    assert scheduler.prepare_restore("later", _KEY, 129, 128) == 0


@pytest.mark.parametrize("already_dispatched", [False, True])
def test_invalidation_drops_only_undispatched_saves(already_dispatched: bool) -> None:
    scheduler = UserStoreScheduler()
    old_plan = None
    if already_dispatched:
        assert scheduler.queue_save("inflight", _KEY, 128, 128, (7,))
        (old_plan,) = scheduler.build_step_metadata().saves
        scheduler.finish_populate("inflight", True)

    assert scheduler.queue_save("queued-v1", _KEY, 128, 128, (8,))
    scheduler.finish_populate("queued-v1", True)
    v2_key = replace(_KEY, history_version="v2")
    assert scheduler.queue_save("queued-v2", v2_key, 128, 128, (9,))
    epoch = scheduler.catalog.epoch(_KEY.version_key)
    assert not scheduler.invalidate_snapshot(_KEY.version_key)
    assert scheduler.catalog.epoch(_KEY.version_key) == epoch + int(already_dispatched)
    assert scheduler.take_released_saves() == (("queued-v1", (8,)),)
    assert not scheduler.invalidate_snapshot(_KEY.version_key)
    assert not scheduler.take_released_saves()

    step = scheduler.build_step_metadata()
    (v2,) = step.saves
    assert v2.key == v2_key
    assert not step.discards
    assert scheduler.has_pending_save("inflight") is already_dispatched
    scheduler.finish_populate("queued-v2", True)
    saved = _save_receipt(v2)
    assert saved.manifest is not None
    manifest = replace(saved.manifest, key=v2_key)
    scheduler.apply_transfer_receipts(
        scheduler.filter_output(_output(replace(saved, manifest=manifest)))
    )
    assert scheduler.catalog.lookup(v2_key) == manifest
    assert scheduler.take_released_saves() == (("queued-v2", (9,)),)

    if old_plan is not None:
        output = _output(_save_receipt(old_plan))
        scheduler.apply_transfer_receipts(scheduler.filter_output(output))
        assert scheduler.take_released_saves() == (("inflight", (7,)),)
        (discard,) = scheduler.build_step_metadata().discards
        assert discard.generation == old_plan.generation
        scheduler.apply_transfer_receipts(scheduler.filter_output(output))
        assert not scheduler.take_released_saves()
    assert scheduler.catalog.lookup(_KEY) is None
    assert scheduler.catalog.lookup(v2_key) == manifest


def test_invalidation_fences_staged_save_before_first_publication() -> None:
    scheduler = UserStoreScheduler(catalog=SnapshotCatalog(max_history_bindings=1))
    version = _KEY.version_key
    assert not scheduler.invalidate_snapshot(version)
    assert not scheduler.catalog._epochs
    assert scheduler.queue_save("request", _KEY, 128, 128, (7,))
    (plan,) = scheduler.build_step_metadata().saves
    conflicting = replace(_KEY, history_digest="b" * 64)
    with pytest.raises(ValueError, match="history changed without a new history_version"):
        scheduler.validate_history(conflicting)
    assert not scheduler.queue_save("different", conflicting, 128, 128, (13,))
    new_key = replace(_KEY, history_version="v2")
    assert not scheduler.queue_save("new", new_key, 128, 128, (13,))
    assert not scheduler.invalidate_snapshot(version)
    assert scheduler.catalog.epoch(version) > 0
    assert not scheduler.reset_cache()
    assert scheduler.queue_save("new", new_key, 128, 128, (13,))
    scheduler.cancel_request("new")
    assert scheduler.take_released_saves() == (("new", (13,)),)

    scheduler.finish_populate("request", True)
    output = _output(_save_receipt(plan))
    scheduler.apply_transfer_receipts(scheduler.filter_output(output))
    assert scheduler.catalog.lookup(_KEY) is None
    assert scheduler.take_released_saves() == (("request", (7,)),)
    assert scheduler.reset_cache()
    assert not scheduler.catalog._epochs
    scheduler.apply_transfer_receipts(scheduler.filter_output(output))
    assert scheduler.catalog.lookup(_KEY) is None
    assert not scheduler.take_released_saves()


@pytest.mark.parametrize("retire_first", [False, True])
def test_save_needs_payload_ack_and_retirement_to_publish(retire_first: bool) -> None:
    scheduler = UserStoreScheduler()
    assert scheduler.queue_save("request", _KEY, 128, 128, (7,))
    (plan,) = scheduler.build_step_metadata().saves
    manifest = _manifest(plan.generation)
    output = _output(_save_receipt(plan))
    if retire_first:
        scheduler.finish_populate("request", True)
        assert not scheduler.take_released_saves()
    else:
        scheduler.apply_transfer_receipts(scheduler.filter_output(output))
        assert scheduler.take_released_saves() == (("request", (7,)),)
    assert scheduler.catalog.lookup(_KEY) is None
    if retire_first:
        scheduler.apply_transfer_receipts(scheduler.filter_output(output))
        assert scheduler.take_released_saves() == (("request", (7,)),)
    else:
        scheduler.finish_populate("request", True)
    assert scheduler.catalog.lookup(_KEY) == manifest
    scheduler.apply_transfer_receipts(scheduler.filter_output(output))
    assert not scheduler.take_released_saves()
    assert not scheduler.has_pending_work()


def test_cancel_before_save_dispatch_releases_no_worker_access_lease() -> None:
    scheduler = UserStoreScheduler(catalog=SnapshotCatalog(max_history_bindings=1))
    assert scheduler.queue_save("request", _KEY, 128, 128, (7,))
    assert scheduler.queue_save("same-history", _KEY, 128, 128, (8,))
    new_key = replace(_KEY, history_version="v2")
    assert not scheduler.queue_save("new", new_key, 128, 128, (13,))
    scheduler.cancel_request("request")
    assert not scheduler.queue_save("new", new_key, 128, 128, (13,))
    scheduler.cancel_request("same-history")
    assert not scheduler.build_step_metadata().saves
    assert scheduler.has_pending_work()
    assert scheduler.take_released_saves() == (("request", (7,)), ("same-history", (8,)))
    assert not scheduler.has_pending_work()
    assert scheduler.queue_save("new", new_key, 128, 128, (13,))


def test_invalid_save_manifest_drains_once_and_frees_history_capacity() -> None:
    scheduler = UserStoreScheduler(catalog=SnapshotCatalog(max_history_bindings=1))
    assert scheduler.queue_save("request", _KEY, 128, 128, (7,))
    plan = scheduler._saves["request"].plan
    manifest = replace(_manifest(plan.generation), layout_id="")
    receipt = replace(_save_receipt(plan), manifest=manifest)
    scheduler.finish_populate("request", True)
    scheduler.apply_transfer_receipts(_output(receipt))
    assert not scheduler.take_released_saves()
    assert scheduler.build_step_metadata().saves == (plan,)
    scheduler.apply_transfer_receipts(scheduler.filter_output(_output(receipt, receipt)))
    assert scheduler.catalog.lookup(_KEY) is None
    assert scheduler.take_released_saves() == (("request", (7,)),)
    assert scheduler.queue_save("next", replace(_KEY, history_version="v2"), 128, 128, (8,))
    assert [item.generation for item in scheduler.build_step_metadata().discards] == [
        plan.generation
    ]


@pytest.mark.parametrize("failure", ["missing", "corrupt", None, "contradiction", "stale"])
def test_matching_restore_failure_retires_only_confirmed_current_generation(
    failure: Literal["missing", "corrupt", "contradiction", "stale"] | None,
) -> None:
    scheduler = UserStoreScheduler(catalog=SnapshotCatalog(max_history_bindings=1))
    _prepare_restore(scheduler, object())
    for block_id, request_id in enumerate(("same-step", "inflight"), 9):
        assert scheduler.prepare_restore(request_id, _KEY, 129, 128) == 128
        scheduler.bind_restore_plan(request_id, object(), 128, (block_id,))
    plan, same_step, inflight = scheduler.build_step_metadata().loads
    if failure == "stale":
        assert scheduler.invalidate_snapshot(_KEY.version_key)
        assert scheduler.catalog.commit(
            _manifest("replacement"), scheduler.catalog.epoch(_KEY.version_key)
        )
    reason: Literal["missing", "corrupt"] | None = None
    if failure is not None:
        reason = "missing" if failure == "missing" else "corrupt"
    receipt = replace(
        _load_receipt(plan, plan.operation_id),
        success=failure == "contradiction",
        error="Failed to restore",
        load_failure=reason,
    )
    result = scheduler.filter_output(
        _output(receipt, _load_receipt(same_step, same_step.operation_id))
    )
    assert result.finished_recving == {"request", "same-step"}
    assert result.failed_recving == (
        {"request", "same-step"} if failure == "stale" else {"request"}
    )
    scheduler.apply_transfer_receipts(result)
    assert scheduler.ready_tokens("same-step") == (0 if failure == "stale" else 128)
    retired = failure in ("missing", "corrupt")
    expected = "replacement" if failure == "stale" else "original"
    assert scheduler.catalog.lookup(_KEY) == (None if retired else _manifest(expected))
    assert not scheduler.build_step_metadata().discards
    scheduler.apply_transfer_receipts(
        scheduler.filter_output(_receive(inflight, inflight.operation_id))
    )
    assert bool(scheduler.build_step_metadata().discards) == (retired or failure == "stale")
    assert scheduler.queue_save("repair", _KEY, 128, 128, (7,)) == retired
    if retired:
        (repair,) = scheduler.build_step_metadata().saves
        scheduler.finish_populate("repair", True)
        scheduler.apply_transfer_receipts(scheduler.filter_output(_output(_save_receipt(repair))))
        assert scheduler.catalog.lookup(_KEY) == _manifest(repair.generation)
        assert scheduler.prepare_restore("healthy", _KEY, 129, 128) == 128


def test_explicit_store_reset_waits_for_inflight_io() -> None:
    scheduler = UserStoreScheduler()
    request = object()
    _prepare_restore(scheduler, request)
    (plan,) = scheduler.build_step_metadata().loads
    assert not scheduler.reset_cache()
    scheduler.apply_transfer_receipts(
        scheduler.filter_output(_receive(plan, plan.operation_id), {"request": request})
    )
    scheduler.finish_request("request")
    assert scheduler.reset_cache()
    assert scheduler.catalog.lookup(_KEY) is None
    (discard,) = scheduler.build_step_metadata().discards
    assert discard.generation == "original"
