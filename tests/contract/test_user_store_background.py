# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-call"

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock
from weakref import ref

import pytest
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR
from vllm_gr.v1.core.sched.beam_async_scheduler import (
    _admit_owner,
    _begin_terminal_drain,
    _queue_user_store_save,
    can_issue_gr_stage,
)
from vllm_gr.v1.core.sched.beam_session import GRResourceStatus, GRSessionStatus
from vllm_gr.v1.core.sched.gr_scheduler import GRSchedulerMixin
from vllm_gr.v1.core.sched.user_store_hooks import release_user_store_save_pins
from vllm_gr.v1.distributed.kv_transfer.user_store.backends.local_host import (
    LocalHostSnapshotStore,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.connector import (
    UserStoreConnector,
    has_user_store_step_work,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
    SnapshotKey,
    SnapshotLoadPlan,
    SnapshotManifest,
    SnapshotReceipt,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.scheduler import (
    UserStoreDiscardReceipt,
    UserStoreMetadata,
    UserStoreScheduler,
    UserStoreWorkerMetadata,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.store import (
    SnapshotCatalog,
    SnapshotStoreError,
    UserStoreDrainError,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.worker import UserStoreWorker

if TYPE_CHECKING:
    from pathlib import Path

    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from vllm_gr.v1.distributed.kv_transfer.user_store.worker import UserStoreTransfer

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_KEY = SnapshotKey("test", "salt", "user", "v1", 128, "a" * 64)


def _connector(kv_cache_config: KVCacheConfig) -> UserStoreConnector:
    transfer = KVTransferConfig(
        kv_connector="UserStoreConnector",
        kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={"store_backend": "local_host"},
    )
    return UserStoreConnector(
        cast("VllmConfig", SimpleNamespace(kv_transfer_config=transfer)),
        KVConnectorRole.SCHEDULER,
        kv_cache_config,
    )


@pytest.fixture
def connector() -> UserStoreConnector:
    return _connector(cast("KVCacheConfig", object()))


def test_connector_dispatches_bound_plan_only_on_zero_token_step(
    connector: UserStoreConnector,
) -> None:
    scheduler = connector.user_store_scheduler
    assert scheduler is not None
    manifest = SnapshotManifest(_KEY, "original", 128, 128, "layout", (32,), ("a" * 64,))
    assert scheduler.catalog.commit(manifest, 0)
    request = cast("Request", SimpleNamespace(request_id="request"))
    assert scheduler.prepare_restore("request", _KEY, 129, 128) == 128
    assert connector.get_num_new_matched_tokens(request, 0) == (128, True)
    assert connector.get_num_new_matched_tokens(request, 2) == (0, False)
    connector.update_state_after_alloc(
        request, cast("KVCacheBlocks", SimpleNamespace(get_block_ids=lambda: ([8, 9],))), 128
    )

    forward = cast("SchedulerOutput", SimpleNamespace(total_num_scheduled_tokens=1))
    forward.kv_connector_metadata = connector.build_connector_meta(forward)
    assert not has_user_store_step_work(forward)
    no_forward = cast("SchedulerOutput", SimpleNamespace(total_num_scheduled_tokens=0))
    metadata = connector.build_connector_meta(no_forward)
    no_forward.kv_connector_metadata = metadata
    assert has_user_store_step_work(no_forward)
    assert isinstance(metadata, UserStoreMetadata)
    (plan,) = metadata.loads
    assert plan.block_ids == (8,)
    assert scheduler.ready_tokens("request") == 0


def test_invalidation_preserves_capacity_for_next_save(
    connector: UserStoreConnector,
) -> None:
    scheduler = connector.user_store_scheduler
    assert scheduler is not None
    transfer = Mock(layout_id="test-layout")
    transfer.payload_sizes.return_value = (1, 1)
    transfer.copy_to_host.return_value = (b"k", b"v")
    worker = UserStoreWorker(LocalHostSnapshotStore(2), cast("UserStoreTransfer", transfer))
    new_key = replace(_KEY, history_version="v2")
    freed: list[int] = []
    old_page = SimpleNamespace(block_id=7)
    new_page = SimpleNamespace(block_id=8)

    def free_blocks(blocks: Iterable[SimpleNamespace]) -> None:
        freed.extend(block.block_id for block in blocks)

    native = SimpleNamespace(
        connector=connector,
        _gr_user_store_save_pins={"v1": (old_page,), "v2": (new_page,)},
        kv_cache_manager=SimpleNamespace(block_pool=SimpleNamespace(free_blocks=free_blocks)),
    )
    try:
        assert scheduler.queue_save("v1", _KEY, 128, 128, (7,))
        scheduler.finish_populate("v1", True)
        assert scheduler.queue_save("v2", new_key, 128, 128, (8,))
        scheduler.finish_populate("v2", True)
        assert connector.has_pending_push_work()
        assert not scheduler.invalidate_snapshot(_KEY.version_key)
        release_user_store_save_pins(native)

        step = cast("SchedulerOutput", SimpleNamespace(total_num_scheduled_tokens=0))
        metadata = connector.build_connector_meta(step)
        assert isinstance(metadata, UserStoreMetadata)
        receipts = tuple(worker.stage_snapshot(plan) for plan in metadata.saves)
        connector.update_connector_output(
            scheduler.filter_output(
                KVConnectorOutput(kv_connector_worker_meta=UserStoreWorkerMetadata(receipts))
            )
        )
        manifest = scheduler.catalog.lookup(new_key)
        assert manifest is not None, receipts
        assert [plan.request_id for plan in metadata.saves] == ["v2"]
        assert not metadata.discards
        assert scheduler.catalog.lookup(_KEY) is None
        assert freed == [7]
        release_user_store_save_pins(native)
        release_user_store_save_pins(native)
        assert freed == [7, 8]
        assert not native._gr_user_store_save_pins
        assert not connector.has_pending_push_work()

        restored = worker.restore_snapshot(SnapshotLoadPlan("read", "restore", manifest, (9,)))
        assert restored.success
        transfer.copy_from_host.assert_called_once_with((9,), (b"k", b"v"))
    finally:
        worker.close()


def test_acked_save_is_idle_after_source_release_until_beam_retires(
    connector: UserStoreConnector,
) -> None:
    scheduler = connector.user_store_scheduler
    assert scheduler is not None
    assert scheduler.queue_save("request", _KEY, 128, 128, (7,))
    assert scheduler.has_pending_save("request")
    assert connector.has_pending_push_work()
    receipt = _save_receipt(scheduler.build_step_metadata(), success=True)
    assert receipt.manifest is not None and connector.has_pending_push_work()
    output = KVConnectorOutput(kv_connector_worker_meta=UserStoreWorkerMetadata((receipt,)))
    connector.update_connector_output(scheduler.filter_output(output))
    assert not scheduler.has_pending_save("request")
    assert connector.has_pending_push_work()  # The scheduler still holds a source pin.
    assert scheduler.take_released_saves() == (("request", (7,)),)
    # Keep-pause can now go idle with the request still waiting to be retired.
    assert scheduler.build_step_metadata() == UserStoreMetadata()
    assert not connector.has_pending_push_work()
    assert scheduler.catalog.lookup(_KEY) is None
    scheduler.finish_populate("request", True)
    assert scheduler.catalog.lookup(_KEY) == receipt.manifest
    assert not connector.has_pending_push_work()


@pytest.fixture
def fused_populate(connector: UserStoreConnector) -> Any:
    class NativeScheduler:
        def __init__(self) -> None:
            self.connector = connector
            native_request = SimpleNamespace(client_index=0)
            self.requests = {"request": native_request}
            self.session = SimpleNamespace(
                session_id="request",
                request=SimpleNamespace(items=(SimpleNamespace(request=native_request),)),
                request_ids=("request",),
                status=GRSessionStatus.RUNNING,
                resource_status=GRResourceStatus.RUNNING,
                issued_stages=3,
                owner_generation=1,
                worker_resources_allocated=True,
                terminal_result_pending=False,
                _pending_terminal_result=None,
                _terminal_emitted=False,
                _in_flight_dispatches={3},
                user_kv=SimpleNamespace(ref=SimpleNamespace(operation="populate")),
            )
            self._gr_owner = "request"
            self._gr_owner_generation = 1
            self._gr_v1_sessions = {"request": self.session}
            self._gr_user_kv_cache = SimpleNamespace(
                publish=Mock(return_value=True), release=Mock()
            )
            self.freed = Mock()
            self.page = SimpleNamespace(block_id=7)
            self._gr_user_store_save_pins = {"request": (self.page,)}
            self.kv_cache_manager = SimpleNamespace(
                block_pool=SimpleNamespace(free_blocks=lambda blocks: self.freed(tuple(blocks)))
            )

        def finish_requests(self, request_ids: Any, status: RequestStatus) -> list[Request]:
            assert status == RequestStatus.FINISHED_ABORTED and self._gr_owner not in self.requests
            return []

        def update_from_output(
            self, scheduler_output: SimpleNamespace, model_runner_output: SimpleNamespace
        ) -> dict[int, EngineCoreOutputs]:
            kv_output = getattr(model_runner_output, "kv_connector_output", None)
            if kv_output is not None:
                connector.update_connector_output(kv_output)
            if not scheduler_output.total_num_scheduled_tokens:
                return {}
            # Native stop processing can retire the Request in the fused stage.
            owner = self._gr_owner
            self.requests.pop(owner)
            return {
                0: EngineCoreOutputs(
                    outputs=[EngineCoreOutput(owner, [0], finish_reason=FinishReason.LENGTH)],
                    finished_requests={owner},
                )
            }

    class Scheduler(GRSchedulerMixin, NativeScheduler):
        def update_gr_from_output(
            self,
            session: SimpleNamespace,
            scheduler_output: SimpleNamespace,
            model_runner_output: SimpleNamespace,
        ) -> SimpleNamespace:
            session._in_flight_dispatches.clear()
            session.worker_resources_allocated = False
            _begin_terminal_drain(session, model_runner_output.terminal)
            return SimpleNamespace(error=None)

        def deliver_fused(self) -> dict[int, EngineCoreOutputs]:
            step = SimpleNamespace(total_num_scheduled_tokens=1)
            owner = self._gr_v1_sessions[self._gr_owner]
            dispatch = SimpleNamespace(owner_generation=owner.owner_generation, dispatch_id=3)
            setattr(step, GR_STAGE_OUTPUT_ATTR, {owner.session_id: dispatch})
            return self.update_from_output(
                step, SimpleNamespace(terminal=SimpleNamespace(failure=None))
            )

        def deliver_save(self, receipt: SnapshotReceipt) -> dict[int, EngineCoreOutputs]:
            step = SimpleNamespace(total_num_scheduled_tokens=0)
            output = KVConnectorOutput(kv_connector_worker_meta=UserStoreWorkerMetadata((receipt,)))
            return self.update_from_output(step, SimpleNamespace(kv_connector_output=output))

    return Scheduler()


def _save_receipt(step: UserStoreMetadata, *, success: bool) -> SnapshotReceipt:
    (plan,) = step.saves
    manifest = (
        SnapshotManifest(plan.key, plan.generation, 128, 128, "layout", (32,), ("a" * 64,))
        if success
        else None
    )
    return SnapshotReceipt(
        plan.request_id,
        plan.operation_id,
        plan.generation,
        "save",
        plan.block_ids,
        success,
        manifest,
        error=None if success else "save failed",
    )


def _enqueue_next_populate(fused_populate: Any) -> SimpleNamespace:
    waiting = SimpleNamespace(**vars(fused_populate.session))
    waiting.session_id = "v2"
    waiting.request_ids = ("v2",)
    waiting.resource_status = GRResourceStatus.WAITING
    waiting.worker_resources_allocated = False
    waiting.issued_stages = 0
    waiting._in_flight_dispatches = set()
    request = SimpleNamespace(client_index=0)
    waiting.request = SimpleNamespace(items=(SimpleNamespace(request=request),))
    fused_populate._gr_v1_sessions["v2"] = waiting
    fused_populate.requests["v2"] = request
    return waiting


@pytest.mark.parametrize("outcome", ["stored", "failed", "invalidated"])
def test_fused_populate_terminal_waits_on_transfer_only_receipt(
    connector: UserStoreConnector, fused_populate: Any, outcome: str
) -> None:
    store = connector.user_store_scheduler
    assert store is not None
    assert store.queue_save("request", _KEY, 128, 128, (7,))

    waiting = _enqueue_next_populate(fused_populate)
    pending = fused_populate.deliver_fused()[0]
    assert pending.outputs[0].finish_reason is None
    assert not pending.finished_requests
    assert set(fused_populate.requests) == {"v2"}
    assert _admit_owner(fused_populate) is fused_populate.session
    assert store.catalog.lookup(_KEY) is None
    fused_populate.freed.assert_not_called()

    receipt = _save_receipt(store.build_step_metadata(), success=outcome != "failed")
    if outcome == "invalidated":
        assert not store.invalidate_snapshot(_KEY.version_key)
    assert not fused_populate.deliver_save(replace(receipt, operation_id="other"))
    assert _admit_owner(fused_populate) is fused_populate.session
    fused_populate.freed.assert_not_called()
    complete = fused_populate.deliver_save(receipt)[0]
    assert complete.finished_requests == {"request"}
    assert complete.outputs[0].finish_reason == FinishReason.LENGTH
    assert complete.outputs[0].kv_transfer_params["gr_batch_result"].failure is None
    assert store.catalog.lookup(_KEY) == (receipt.manifest if outcome == "stored" else None)
    assert not fused_populate.deliver_save(receipt)
    fused_populate.freed.assert_called_once_with((fused_populate.page,))

    assert _admit_owner(fused_populate) is waiting
    waiting._in_flight_dispatches.add(3)
    next_key = replace(_KEY, history_version="v2")
    page = SimpleNamespace(block_id=8)
    assert store.queue_save("v2", next_key, 128, 128, (8,))
    fused_populate._gr_user_store_save_pins["v2"] = (page,)
    assert not fused_populate.deliver_fused()[0].finished_requests
    next_receipt = _save_receipt(store.build_step_metadata(), success=True)
    assert fused_populate.deliver_save(next_receipt)[0].finished_requests == {"v2"}
    assert store.catalog.lookup(next_key) == next_receipt.manifest
    assert fused_populate.freed.call_count == 2
    fused_populate.freed.assert_called_with((page,))


@pytest.mark.parametrize("outcome", ["completed", "cancelled"])
def test_delayed_save_with_native_pages(
    connector: UserStoreConnector, fused_populate: Any, outcome: str
) -> None:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks

    from vllm_gr.config.models import UserKVConfig
    from vllm_gr.user_kv import UserKVRef, history_token_digest
    from vllm_gr.v1.core.user_kv_cache import UserKVCache, UserKVGraphPolicy

    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=128)
    live_blocks: dict[str, KVCacheBlocks] = {}
    manager = SimpleNamespace(
        block_pool=pool,
        get_blocks=lambda request_id: live_blocks[request_id],
        empty_kv_cache_blocks=KVCacheBlocks(([],)),
        create_kv_cache_blocks=KVCacheBlocks,
    )
    cache = UserKVCache(
        cast("KVCacheManager", manager),
        UserKVConfig(True, "test", 1, 1),
        128,
        Mock(spec=UserKVGraphPolicy),
    )
    fused_populate._gr_user_kv_cache = cache
    fused_populate.kv_cache_manager = manager
    fused_populate._gr_user_store_save_pins.clear()

    store = connector.user_store_scheduler
    assert store is not None
    initial_free = pool.get_num_free_blocks()
    prompt = [1] * 128 + [2]
    digest = history_token_digest(prompt[:128])
    key = replace(_KEY, history_digest=digest)
    v1 = fused_populate.session
    v2 = _enqueue_next_populate(fused_populate)
    v2_key = replace(key, history_version="v2")

    def prepare_save(session: Any, snapshot_key: SnapshotKey) -> KVCacheBlock:
        (page,) = pool.get_new_blocks(1)
        request = cast(
            "EngineCoreRequest",
            SimpleNamespace(prompt_token_ids=prompt, cache_salt=snapshot_key.cache_salt),
        )
        spec = UserKVRef(snapshot_key.uid, snapshot_key.history_version, 128, digest, "populate")
        state = cache.admit(request, spec.to_wire(), 4)
        cache.plan_prefill(state, len(prompt))
        live_blocks[session.session_id] = KVCacheBlocks(([page],))
        cache.stage(state, session.session_id, (page.block_id,))
        session.user_kv = state
        _queue_user_store_save(fused_populate, cache, state, session.session_id)
        assert page.ref_cnt == 3

        # Native stop retires its reference. The staged and save pins remain.
        pool.free_blocks((page,))
        return page

    def save_receipt() -> SnapshotReceipt:
        no_forward = cast("SchedulerOutput", SimpleNamespace(total_num_scheduled_tokens=0))
        metadata = connector.build_connector_meta(no_forward)
        assert isinstance(metadata, UserStoreMetadata)
        return _save_receipt(metadata, success=True)

    old_page = prepare_save(v1, key)
    assert not fused_populate.deliver_fused()[0].finished_requests
    assert _admit_owner(fused_populate) is v1
    assert not can_issue_gr_stage(fused_populate, v2)
    assert old_page.ref_cnt == 2
    assert pool.get_num_free_blocks() == initial_free - 1
    assert not cache._entries
    assert store.catalog.lookup(key) is None

    old_receipt = save_receipt()
    assert not fused_populate.deliver_save(replace(old_receipt, operation_id="stale"))
    assert old_page.ref_cnt == 2
    assert _admit_owner(fused_populate) is v1
    if outcome == "cancelled":
        fused_populate.finish_requests([v1.session_id], RequestStatus.FINISHED_ABORTED)
        assert not cache._entries
        assert store.catalog.lookup(key) is None
    else:
        assert fused_populate.deliver_save(old_receipt)[0].finished_requests == {v1.session_id}
        assert cache._entries[v1.user_kv.key].blocks == (old_page,)
        assert store.catalog.lookup(key) == old_receipt.manifest
    assert old_page.ref_cnt == 1

    assert _admit_owner(fused_populate) is v2
    assert can_issue_gr_stage(fused_populate, v2)
    v2._in_flight_dispatches.add(3)
    new_page = prepare_save(v2, v2_key)
    assert not fused_populate.deliver_fused()[0].finished_requests
    assert new_page.ref_cnt == 2
    new_receipt = save_receipt()
    assert fused_populate.deliver_save(new_receipt)[0].finished_requests == {v2.session_id}
    assert cache._entries[v2.user_kv.key].blocks == (new_page,)
    assert store.catalog.lookup(v2_key) == new_receipt.manifest
    assert new_page.ref_cnt == 1

    if outcome == "cancelled":
        assert old_page.ref_cnt == 1
        assert not fused_populate.deliver_save(old_receipt)
        assert store.catalog.lookup(key) is None
        (discard,) = store.build_step_metadata().discards
        assert discard.generation == old_receipt.generation

    assert not fused_populate.deliver_save(old_receipt)
    assert (old_page.ref_cnt, new_page.ref_cnt) == (0, 1)
    assert pool.get_num_free_blocks() == initial_free - 1
    assert cache._entries[v2.user_kv.key].blocks == (new_page,)
    assert store.catalog.lookup(v2_key) == new_receipt.manifest


@pytest.mark.parametrize("dispatched", [True, False])
def test_abort_fused_populate_after_native_removes_request(
    connector: UserStoreConnector, fused_populate: Any, dispatched: bool
) -> None:
    store = connector.user_store_scheduler
    assert store is not None
    assert store.queue_save("request", _KEY, 128, 128, (7,))
    fused_populate.deliver_fused()
    assert not fused_populate.requests
    receipt = _save_receipt(store.build_step_metadata(), success=True) if dispatched else None
    fused_populate.finish_requests("request", RequestStatus.FINISHED_ABORTED)
    assert not fused_populate._gr_v1_sessions
    if receipt is not None:
        fused_populate.freed.assert_not_called()
        assert not fused_populate.deliver_save(receipt)
    fused_populate.freed.assert_called_once_with((fused_populate.page,))
    assert store.catalog.lookup(_KEY) is None


def test_fused_populate_uses_save_acknowledged_before_terminal(
    connector: UserStoreConnector,
    fused_populate: Any,
) -> None:
    store = connector.user_store_scheduler
    assert store is not None
    assert store.queue_save("request", _KEY, 128, 128, (7,))
    receipt = _save_receipt(store.build_step_metadata(), success=True)
    assert not fused_populate.deliver_save(receipt)
    assert store.catalog.lookup(_KEY) is None
    complete = fused_populate.deliver_fused()[0]
    assert complete.finished_requests == {"request"}
    assert complete.outputs[0].finish_reason == FinishReason.LENGTH
    assert store.catalog.lookup(_KEY) == receipt.manifest
    fused_populate.freed.assert_called_once_with((fused_populate.page,))


def test_fused_populate_without_queued_save_finalizes_immediately(fused_populate: Any) -> None:
    fused_populate._gr_user_store_save_pins.clear()
    complete = fused_populate.deliver_fused()[0]
    assert complete.finished_requests == {"request"}
    assert complete.outputs[0].finish_reason == FinishReason.LENGTH
    assert not fused_populate._gr_v1_sessions
    fused_populate.freed.assert_not_called()


def test_fused_populate_at_history_binding_capacity_still_finalizes(
    connector: UserStoreConnector, fused_populate: Any
) -> None:
    store = connector.user_store_scheduler
    assert store is not None
    store.catalog = SnapshotCatalog(max_history_bindings=1)
    manifest = SnapshotManifest(_KEY, "original", 128, 128, "layout", (32,), ("a" * 64,))
    assert store.catalog.commit(manifest, 0)
    state = fused_populate.session.user_kv
    state.key = ("test", "salt", "user")
    state.ref = SimpleNamespace(
        operation="populate", history_version="v2", history_length=128, history_digest="b" * 64
    )
    state.pending = SimpleNamespace(blocks=(fused_populate.page,))
    fused_populate._gr_user_store_save_pins.clear()
    cache = fused_populate._gr_user_kv_cache
    cache.block_size = 128
    cache.manager = SimpleNamespace(block_pool=SimpleNamespace(touch=Mock()))
    _queue_user_store_save(fused_populate, cache, state, "request")
    assert not store.has_pending_save("request")
    cache.manager.block_pool.touch.assert_not_called()
    complete = fused_populate.deliver_fused()[0]
    assert complete.finished_requests == {"request"}
    assert complete.outputs[0].finish_reason == FinishReason.LENGTH
    assert not fused_populate._gr_v1_sessions
    assert store.catalog.lookup(_KEY) == manifest
    fused_populate.freed.assert_not_called()


def _discard_result(*receipts: UserStoreDiscardReceipt) -> KVConnectorOutput:
    return KVConnectorOutput(kv_connector_worker_meta=UserStoreWorkerMetadata((), receipts))


def test_native_finish_releases_restore_state(tmp_path: Path) -> None:
    """Drive real native request completion with simulated Beam and transfer results."""
    from tests.v1.engine.test_async_scheduling_scheduler import (
        _beam_request,
        _make_scheduler,
    )
    from tests.v1.engine.test_gr_admission_queue import worker_receipt
    from vllm_gr.config.models import UserKVConfig
    from vllm_gr.user_kv import USER_KV_EXTRA_ARG, UserKVRef, history_token_digest
    from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_WORKER_RESULT_ATTR
    from vllm_gr.v1.core.user_kv_cache import UserKVCache

    # The host scheduler fixture has 16-token blocks and a simulated executor.
    scheduler = _make_scheduler(tmp_path, prefix_caching=True)
    scheduler.connector = _connector(scheduler.kv_cache_config)
    scheduler.recompute_kv_load_failures = scheduler.defer_block_free = True
    scheduler._gr_user_kv_cache = UserKVCache(
        scheduler.kv_cache_manager, UserKVConfig(True, "test", 2, 4), 16, Mock()
    )
    store = scheduler.connector.user_store_scheduler
    assert store is not None
    digest = history_token_digest([1] * 16)
    key = SnapshotKey("test", None, "user", "v1", 16, digest)
    reference = UserKVRef("user", "v1", 16, digest, "reuse")
    pool = scheduler.kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()

    # Native stop and its request_finished callback precede the save receipt.
    seed = _beam_request("seed", prompt=32, n=1)
    seed.gr_batch_request.items[0].request.sampling_params.extra_args = {
        USER_KV_EXTRA_ARG: replace(reference, operation="populate").to_wire()
    }
    scheduler.add_request(seed)
    prefill = scheduler.schedule()
    pending = scheduler.update_from_output(prefill, worker_receipt(scheduler, prefill))
    assert not pending[0].finished_requests and store.has_pending_save("seed")
    assert "seed" not in scheduler.requests and scheduler._gr_owner == "seed"
    save = scheduler.schedule()
    assert not save.total_num_scheduled_tokens
    (write,) = save.kv_connector_metadata.saves
    manifest = SnapshotManifest(key, write.generation, 16, 16, "layout", (32,), ("a" * 64,))
    ack = SnapshotReceipt(
        "seed", write.operation_id, write.generation, "save", write.block_ids, True, manifest
    )
    output = worker_receipt(scheduler, save)
    output.kv_connector_output = KVConnectorOutput(
        kv_connector_worker_meta=UserStoreWorkerMetadata((ack,))
    )
    assert scheduler.update_from_output(save, output)[0].finished_requests == {"seed"}
    assert scheduler.reset_prefix_cache(reset_connector=False)
    assert store.catalog.lookup(key) == manifest

    for i in range(1000):
        rid = f"reuse-{i}"
        mode = ("hit", "retry", "abort", "early")[i % 4]
        request = _beam_request(rid, prompt=32, n=1)
        request.gr_batch_request.items[0].request.sampling_params.extra_args = {
            USER_KV_EXTRA_ARG: reference.to_wire()
        }
        scheduler.add_request(request)
        frame = scheduler.schedule()
        assert frame.total_num_scheduled_tokens == 0
        (plan,) = frame.kv_connector_metadata.loads
        if mode == "abort":
            scheduler.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
            assert store.has_pending_restore(rid) and pool.get_num_free_blocks() < free
        retry = mode == "retry"
        receipt = SnapshotReceipt(
            rid,
            plan.operation_id,
            manifest.generation,
            "load",
            plan.block_ids,
            not retry,
            error="transient" if retry else None,
        )
        result = worker_receipt(scheduler, frame)
        # Stale failure flags must not override a matching success during native accounting.
        result.kv_connector_output = KVConnectorOutput(
            failed_recving={rid} if i == 0 else set(),
            invalid_block_ids=set(plan.block_ids) if i == 0 else set(),
            kv_connector_worker_meta=UserStoreWorkerMetadata((receipt,)),
        )
        scheduler.update_from_output(frame, result)
        if mode != "abort":
            assert store.has_restore_state(rid)
            stage = scheduler.schedule()
            assert stage.num_scheduled_tokens == {rid: 32 if retry else 16}
            result = worker_receipt(scheduler, stage)
            if mode == "early":
                reports = getattr(result, GR_WORKER_RESULT_ATTR)
                reports[rid] = replace(reports[rid], resources_released=False)
            output = scheduler.update_from_output(stage, result)
            if mode == "early":
                assert rid not in scheduler.requests and scheduler._gr_owner == rid
                assert not store.has_restore_state(rid) and not output[0].finished_requests
                retire = scheduler.schedule()
                assert getattr(retire, GR_RETIRE_OUTPUT_ATTR) is not None
                output = scheduler.update_from_output(retire, worker_receipt(scheduler, retire))
            assert output[0].finished_requests == {rid}
            assert output[0].outputs[0].finish_reason == FinishReason.LENGTH

        if scheduler.has_requests():
            cleanup = scheduler.schedule()
            assert not cleanup.total_num_scheduled_tokens
            scheduler.update_from_output(cleanup, worker_receipt(scheduler, cleanup))
        assert not scheduler.requests and not scheduler._gr_v1_sessions
        assert not scheduler._gr_store_steps and scheduler._gr_owner is None
        assert not store._candidates and not store._loads and not store._queued_loads
        assert not store._ready and not store._failed_loads and not store._cancelled_loads
        assert not getattr(scheduler, "_gr_user_store_save_pins", {})
        assert pool.get_num_free_blocks() == free and not store.has_pending_work()
    assert store.catalog.lookup(key) == manifest


def test_uncertain_discard_cannot_be_reported_as_retryable(
    connector: UserStoreConnector, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = connector.user_store_scheduler
    assert store is not None
    assert store.catalog.commit(
        SnapshotManifest(_KEY, "g", 128, 128, "layout", (1,), ("0" * 64,)), 0
    )
    assert store.invalidate_snapshot(_KEY.version_key)
    worker = Mock()
    worker.discard.side_effect = UserStoreDrainError("device busy")
    monkeypatch.setattr(connector, "_worker", worker)
    monkeypatch.setattr(connector, "_get_connector_metadata", store.build_step_metadata)
    with pytest.raises(UserStoreDrainError, match="device busy"):
        connector.start_load_kv(cast("ForwardContext", None))
    assert connector.build_connector_worker_meta() is None


def _queue_discard(connector: UserStoreConnector) -> UserStoreScheduler:
    scheduler = connector.user_store_scheduler
    assert scheduler is not None
    assert scheduler.catalog.commit(
        SnapshotManifest(_KEY, "original", 128, 128, "layout", (32,), ("a" * 64,)), 0
    )
    assert scheduler.reset_cache()
    assert scheduler.catalog.lookup(_KEY) is None
    return scheduler


def test_discard_retries_after_worker_exception_and_ignores_old_ack(
    connector: UserStoreConnector, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = _queue_discard(connector)
    discard = Mock(side_effect=[SnapshotStoreError("transient Mooncake remove failure"), True])
    monkeypatch.setattr(connector, "_worker", SimpleNamespace(discard=discard))

    def run_worker_step(step: UserStoreMetadata) -> UserStoreDiscardReceipt:
        monkeypatch.setattr(connector, "_get_connector_metadata", lambda: step)
        connector.start_load_kv(cast("ForwardContext", None))
        metadata = connector.build_connector_worker_meta()
        assert isinstance(metadata, UserStoreWorkerMetadata)
        assert not metadata.receipts
        (receipt,) = metadata.discard_receipts
        assert connector.build_connector_worker_meta() is None
        return receipt

    first_step = scheduler.build_step_metadata()
    (first,) = first_step.discards
    assert scheduler.build_step_metadata() == UserStoreMetadata()
    receipt = run_worker_step(first_step)
    assert receipt.generation == first.generation == "original"
    assert receipt.operation_id == first.operation_id
    assert not receipt.success
    connector.update_connector_output(scheduler.filter_output(_discard_result(receipt, receipt)))
    assert connector.has_pending_push_work()

    retry_step = scheduler.build_step_metadata()
    (retry,) = retry_step.discards
    assert retry.generation == first.generation
    assert retry.operation_id != first.operation_id
    assert retry.attempt == first.attempt + 1
    old_success = _discard_result(replace(receipt, success=True))
    assert scheduler.filter_output(old_success).kv_connector_worker_meta is None
    connector.update_connector_output(old_success)
    assert connector.has_pending_push_work()
    assert scheduler.build_step_metadata() == UserStoreMetadata()

    accepted = run_worker_step(retry_step)
    assert accepted.success
    connector.update_connector_output(scheduler.filter_output(_discard_result(receipt, accepted)))
    connector.update_connector_output(_discard_result(accepted))
    assert not connector.has_pending_push_work()
    assert scheduler.build_step_metadata() == UserStoreMetadata()
    assert [call.args for call in discard.call_args_list] == [("original",), ("original",)]


def test_worker_deferred_discard_retires_step_without_claiming_deletion(
    connector: UserStoreConnector, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = _queue_discard(connector)
    worker = Mock()
    worker.discard.return_value = False
    monkeypatch.setattr(connector, "_worker", worker)
    step = scheduler.build_step_metadata()
    (plan,) = step.discards
    monkeypatch.setattr(connector, "_get_connector_metadata", lambda: step)
    connector.start_load_kv(cast("ForwardContext", None))
    metadata = connector.build_connector_worker_meta()
    assert isinstance(metadata, UserStoreWorkerMetadata)
    (receipt,) = metadata.discard_receipts
    assert receipt.operation_id == plan.operation_id
    assert not receipt.success
    assert receipt.deferred
    worker.discard.assert_called_once_with("original")

    connector.update_connector_output(scheduler.filter_output(_discard_result(receipt)))
    assert not connector.has_pending_push_work()
    assert scheduler.build_step_metadata() == UserStoreMetadata()


def test_discard_retry_budget_reaches_idle_on_permanent_failure(
    connector: UserStoreConnector, caplog: pytest.LogCaptureFixture
) -> None:
    scheduler = _queue_discard(connector)
    for attempt in range(1, 4):
        (plan,) = scheduler.build_step_metadata().discards
        assert plan.attempt == attempt
        receipt = UserStoreDiscardReceipt(plan.generation, plan.operation_id, False, "still busy")
        connector.update_connector_output(scheduler.filter_output(_discard_result(receipt)))
    assert "discard exhausted 3 attempts" in caplog.text
    assert not connector.has_pending_push_work()
    assert scheduler.build_step_metadata() == UserStoreMetadata()


@pytest.mark.parametrize("close_fails", [False, True])  # type: ignore[misc]
def test_connector_shutdown_releases_worker_ownership(close_fails: bool) -> None:
    store = Mock()
    close = store.close
    if close_fails:
        close.side_effect = RuntimeError("store close failed")

    class Transfer:
        def register_kv_caches(self, views: object) -> None:
            self.views = views

    connector = object.__new__(UserStoreConnector)
    worker = UserStoreWorker(store, cast("UserStoreTransfer", Transfer()))
    connector._worker = worker
    view = Mock()
    view_ref = ref(view)
    worker.register_kv_caches({"layer": view})
    del view, worker
    assert view_ref() is not None

    if close_fails:
        with pytest.raises(RuntimeError, match="store close failed"):
            connector.shutdown()
        assert view_ref() is not None
    else:
        connector.shutdown()
        assert view_ref() is None

    # The native KV connector wrapper can still retain this connector.
    assert connector._worker is None
    connector.shutdown()
    close.assert_called_once_with()
