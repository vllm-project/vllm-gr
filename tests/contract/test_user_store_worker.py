# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, Thread
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_gr.v1.distributed.kv_transfer.user_store import worker as worker_module
from vllm_gr.v1.distributed.kv_transfer.user_store.backends.local_host import (
    LocalHostSnapshotStore,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
    SnapshotKey,
    SnapshotLoadPlan,
    SnapshotReceipt,
    SnapshotSavePlan,
    is_valid_receipt,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.store import (
    SnapshotCatalog,
    SnapshotStoreError,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.worker import (
    UserStoreDrainError,
    UserStoreWorker,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _worker() -> tuple[UserStoreWorker, Mock, Mock, SnapshotLoadPlan]:
    store = Mock(wraps=LocalHostSnapshotStore(16))
    transfer = Mock(layout_id="test-layout")
    transfer.payload_sizes.return_value = (2, 2)
    transfer.copy_to_host.return_value = (b"kk", b"vv")
    worker = UserStoreWorker(store, transfer)
    key = SnapshotKey("scope", None, "uid", "v1", 2, "0" * 64)
    plan = SnapshotSavePlan("producer", "write", key, "g", 2, 1, (1, 4))
    saved = worker.stage_snapshot(plan)
    assert saved.success and saved.manifest
    return worker, store, transfer, SnapshotLoadPlan("consumer", "read", saved.manifest, (3, 2))


def test_restore_verifies_data_and_copies_to_the_requested_pages() -> None:
    worker, store, transfer, plan = _worker()
    result = worker.restore_snapshot(plan)
    assert result.success and result.operation_id == "read" and result.block_ids == (3, 2)
    transfer.copy_from_host.assert_called_once_with((3, 2), (b"kk", b"vv"))
    for payloads in ((b"xx", b"vv"), (b"x", b"vv")):
        store.batch_get.return_value = payloads
        receipt = worker.restore_snapshot(replace(plan, block_ids=(5, 6)))
        assert not receipt.success and receipt.load_failure == "corrupt"
    assert transfer.copy_from_host.call_count == 1


def test_missing_local_generation_is_reported_without_device_access() -> None:
    _, _, transfer, plan = _worker()
    store = LocalHostSnapshotStore(64)
    worker = UserStoreWorker(store, transfer)
    store.batch_put("g", (b"kk", b"vv"))
    assert store.discard("g")
    assert worker.restore_snapshot(plan).load_failure == "missing"
    transfer.copy_from_host.assert_not_called()


def test_indeterminate_read_failure_allows_the_same_generation_to_retry() -> None:
    worker, store, transfer, plan = _worker()
    store.batch_get.side_effect = TimeoutError()
    failed = worker.restore_snapshot(plan)
    assert not failed.success and failed.load_failure is None and failed.error
    transfer.copy_from_host.assert_not_called()
    store.batch_get.side_effect = None
    assert worker.restore_snapshot(replace(plan, operation_id="retry")).success


def test_incompatible_layout_and_over_budget_plan_fail_before_backend_read() -> None:
    worker, store, transfer, plan = _worker()
    for fields in (dict(layout_id="other"), dict(digests=()), dict(digests=None)):
        bad = replace(plan, manifest=replace(plan.manifest, **fields))
        assert not worker.restore_snapshot(bad).success
    assert not UserStoreWorker(store, transfer, max_snapshot_bytes=3).restore_snapshot(plan).success
    store.batch_get.assert_not_called()
    transfer.copy_from_host.assert_not_called()


def test_unconfirmed_device_drain_never_reports_safe_failure() -> None:
    worker, _, transfer, plan = _worker()
    transfer.copy_from_host.side_effect = UserStoreDrainError("device lost")
    with pytest.raises(UserStoreDrainError, match="device lost"):
        worker.restore_snapshot(plan)


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])  # type: ignore[misc]
@pytest.mark.parametrize("after_copy", [False, True])  # type: ignore[misc]
def test_ascend_fence_failure_quarantines_worker(
    monkeypatch: pytest.MonkeyPatch, failure: type[BaseException], after_copy: bool
) -> None:
    # Host coverage uses CPU views and the real Ascend adapter's transfer methods.
    # Registration and the device layout are exercised by the native Ascend suite.
    with patch.dict(sys.modules, {"torch_npu": ModuleType("torch_npu")}):
        from vllm_gr.platforms.npu.gr.user_store_transfer import AscendUserStoreTransfer

    transfer = AscendUserStoreTransfer.__new__(AscendUserStoreTransfer)
    pages = torch.tensor([[0, 0], [7, 8], [0, 0], [0, 0]], dtype=torch.uint8)
    transfer._tensors = (pages,)
    transfer._num_blocks = len(pages)
    transfer._block_size = 1
    transfer._page_sizes = (2,)
    transfer._page_shapes = ((2,),)
    transfer._layout_id = "test-layout"
    synchronize = Mock()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=synchronize), raising=False)

    worker = UserStoreWorker(LocalHostSnapshotStore(16), transfer)
    key = SnapshotKey("scope", None, "uid", "v1", 1, "0" * 64)
    saved = worker.stage_snapshot(SnapshotSavePlan("producer", "write", key, "g", 1, 1, (1,)))
    assert saved.success and saved.manifest is not None
    load = SnapshotLoadPlan("consumer", "read", saved.manifest, (2,))
    synchronize.reset_mock()
    error = failure("Ascend fence interrupted")
    synchronize.side_effect = [None, error] if after_copy else [error]

    with pytest.raises(UserStoreDrainError, match="Could not drain Ascend") as caught:
        worker.restore_snapshot(load)
    assert caught.value.__cause__ is error
    assert synchronize.call_count == (2 if after_copy else 1)
    assert pages[2].tolist() == ([7, 8] if after_copy else [0, 0])
    synchronize.side_effect = None
    with pytest.raises(UserStoreDrainError, match="quarantined"):
        worker.restore_snapshot(replace(load, block_ids=(3,)))
    assert pages[3].tolist() == [0, 0]
    assert synchronize.call_count == (2 if after_copy else 1)
    with pytest.raises(UserStoreDrainError, match="quarantined"):
        worker.close()


def _local_worker() -> tuple[UserStoreWorker, LocalHostSnapshotStore, Mock, SnapshotSavePlan]:
    store = LocalHostSnapshotStore(4)
    transfer = Mock(layout_id="test-layout")
    transfer.payload_sizes.return_value = (2, 2)
    transfer.copy_to_host.return_value = (b"kk", b"vv")
    key = SnapshotKey("scope", None, "uid", "v1", 2, "0" * 64)
    plan = SnapshotSavePlan("producer", "write", key, "g", 2, 1, (1, 4))
    return UserStoreWorker(store, transfer), store, transfer, plan


def test_local_short_payload_retires_generation_and_releases_original_capacity() -> None:
    worker, store, transfer, plan = _local_worker()
    catalog = SnapshotCatalog()
    saved = worker.stage_snapshot(plan)
    assert saved.success and saved.manifest is not None
    assert catalog.commit(saved.manifest, catalog.epoch(plan.key.version_key))
    with pytest.raises(SnapshotStoreError, match="do not match the request"):
        store.batch_get(plan.generation, (1, 2))
    store._payloads[plan.generation] = (b"x", b"vv")

    load = SnapshotLoadPlan("consumer", "restore", saved.manifest, (3, 2))
    result = worker.restore_snapshot(load)
    assert not result.success and result.load_failure == "corrupt"
    transfer.copy_from_host.assert_not_called()
    assert catalog.invalidate_generation(plan.key, result.generation) == saved.manifest
    assert worker.discard(result.generation)

    replaced = worker.stage_snapshot(replace(plan, generation="replacement"))
    assert replaced.success and replaced.manifest is not None
    assert catalog.commit(replaced.manifest, catalog.epoch(plan.key.version_key))
    assert worker.restore_snapshot(replace(load, manifest=replaced.manifest)).success


@pytest.mark.parametrize("wrapped", [False, True], ids=["local-host", "host-wrapper"])  # type: ignore[misc]
def test_local_full_store_rejects_before_copy_and_hash(wrapped: bool) -> None:
    worker, store, transfer, plan = _local_worker()
    if wrapped:
        worker = UserStoreWorker(Mock(wraps=store), transfer)
    assert worker.stage_snapshot(plan).success
    transfer.copy_to_host.reset_mock()
    with patch.object(
        worker_module, "_payload_digests", wraps=worker_module._payload_digests
    ) as digests:
        receipt = worker.stage_snapshot(replace(plan, generation="full"))
        assert not receipt.success and receipt.error and "insufficient capacity" in receipt.error
        assert (transfer.copy_to_host.call_count, digests.call_count) == (0, 0)
    assert store.batch_get(plan.generation, (2, 2)) == (b"kk", b"vv")


def test_local_reservation_blocks_competing_writes_and_releases_after_failed_copy() -> None:
    worker, store, transfer, plan = _local_worker()
    copying, finish = Event(), Event()

    def fail_copy(_: tuple[int, ...]) -> tuple[bytes, ...]:
        if copying.is_set():
            return b"kk", b"vv"
        copying.set()
        assert finish.wait(timeout=3)
        raise SnapshotStoreError("D2H failed")

    transfer.copy_to_host.side_effect = fail_copy
    other = replace(plan, generation="other")
    with ThreadPoolExecutor() as pool:
        first = pool.submit(worker.stage_snapshot, plan)
        try:
            assert copying.wait(timeout=3)
            rejected = worker.stage_snapshot(other)
            assert not rejected.success and rejected.error
            assert "insufficient capacity" in rejected.error
            transfer.copy_to_host.assert_called_once()
            with pytest.raises(SnapshotStoreError, match="insufficient capacity"):
                store.batch_put("direct", (b"kk", b"vv"))
        finally:
            finish.set()
        failed = first.result(timeout=3)
        assert not failed.success and failed.error == "D2H failed"

    transfer.copy_to_host.side_effect = None
    assert worker.stage_snapshot(other).success


@pytest.mark.parametrize("saving", [True, False])  # type: ignore[misc]
def test_local_close_waits_for_both_copy_directions(saving: bool) -> None:
    worker, store, transfer, plan = _local_worker()
    entered, release = Event(), Event()
    saved = worker.stage_snapshot(plan)
    assert saved.manifest is not None
    load = SnapshotLoadPlan("consumer", "read", saved.manifest, (3, 2))
    if saving:
        worker.discard(plan.generation)

    def block(*args: object) -> tuple[bytes, ...]:
        entered.set()
        assert release.wait(timeout=5)
        return b"kk", b"vv"

    copy = transfer.copy_to_host if saving else transfer.copy_from_host
    copy.side_effect = block
    with patch.object(store, "close", wraps=store.close) as close, ThreadPoolExecutor(3) as pool:
        pending = (
            pool.submit(worker.stage_snapshot, plan)
            if saving
            else pool.submit(worker.restore_snapshot, load)
        )
        try:
            assert entered.wait(timeout=3)
            closing = pool.submit(worker.close)
            with worker._idle:
                assert worker._idle.wait_for(lambda: worker._closing, timeout=2)
            other = pool.submit(worker.close)
            assert not closing.done() and not other.done()
            close.assert_not_called()
            transfer.reset_mock()
            assert not worker.stage_snapshot(plan).success
            assert not worker.restore_snapshot(load).success
            with pytest.raises(SnapshotStoreError, match="closed"):
                worker.register_kv_caches({})
            with pytest.raises(SnapshotStoreError, match="closed"):
                worker.discard(plan.generation)
            assert not transfer.mock_calls
        finally:
            release.set()
        assert pending.result(timeout=3).success
        closing.result(timeout=3)
        other.result(timeout=3)
        worker.close()
        close.assert_called_once_with()
    assert not worker.stage_snapshot(plan).success
    assert not worker.restore_snapshot(load).success
    assert not transfer.mock_calls


@pytest.mark.parametrize("saving", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize("error", [AssertionError(), AttributeError("broken adapter")])  # type: ignore[misc]
def test_unexpected_adapter_errors_propagate(saving: bool, error: Exception) -> None:
    worker, _, transfer, plan = _local_worker()
    transfer.payload_sizes.side_effect = error
    with pytest.raises(type(error)):
        if saving:
            worker.stage_snapshot(plan)
        else:
            _, _, _, read = _worker()
            worker.restore_snapshot(read)
    worker.close()


@pytest.mark.parametrize("unsafe", [True, False])  # type: ignore[misc]
def test_partial_host_restore_observes_final_drain(unsafe: bool) -> None:
    worker, _, transfer, load = _worker()
    pages: dict[int, bytes] = {}

    def partial(blocks: tuple[int, ...], payloads: tuple[bytes, ...]) -> None:
        try:
            pages[blocks[0]] = payloads[0][:1]
            raise SnapshotStoreError("second page failed")
        finally:
            transfer.drain()

    transfer.copy_from_host.side_effect = partial
    if unsafe:
        transfer.drain.side_effect = UserStoreDrainError("device lost")
        with pytest.raises(UserStoreDrainError):
            worker.restore_snapshot(load)
        with pytest.raises(UserStoreDrainError):
            worker.close()
    else:
        receipt = worker.restore_snapshot(load)
        assert not receipt.success and receipt.load_failure is None
    assert pages == {3: b"k"}
    assert worker.successful_restores == 0
    transfer.drain.assert_called_once()


def test_failed_save_fence_never_puts_or_leaks_reservation() -> None:
    worker, store, transfer, plan = _local_worker()
    transfer.drain.side_effect = [None, UserStoreDrainError("final drain")]

    def copy_then_fence(blocks: tuple[int, ...]) -> tuple[bytes, ...]:
        transfer.drain()
        assert blocks == plan.block_ids
        staged = (b"keys", b"vals")
        transfer.drain()
        return staged

    transfer.copy_to_host.side_effect = copy_then_fence
    with pytest.raises(UserStoreDrainError):
        worker.stage_snapshot(plan)
    assert transfer.drain.call_count == 2
    assert not store._payloads and not store._sizes and store._used_bytes == 0
    with pytest.raises(UserStoreDrainError):
        worker.close()


def test_receipts_reject_contradictory_success_fields() -> None:
    _, _, _, plan = _worker()
    saved = SnapshotReceipt("r", "op", "g", "save", (1,), True, manifest=plan.manifest)
    assert is_valid_receipt(saved)
    assert not is_valid_receipt(replace(saved, error="failed"))
    assert not is_valid_receipt(replace(saved, load_failure="missing"))
    assert not is_valid_receipt(replace(saved, kind="load"))
    assert not is_valid_receipt(replace(saved, success=False, error="failed"))
    assert is_valid_receipt(replace(saved, kind="load", manifest=None))


def test_inflight_restore_cannot_copy_after_worker_quarantine() -> None:
    worker, _, transfer, plan = _worker()
    first_copy, failed_fence = Event(), Event()
    second_sizes, resume_second = Event(), Event()
    other = replace(plan, request_id="other", block_ids=(5, 6))

    def sizes(blocks: tuple[int, ...], _: int) -> tuple[int, ...]:
        if blocks == other.block_ids:
            second_sizes.set()
            assert resume_second.wait(timeout=5)
        return (2, 2)

    def copy(blocks: tuple[int, ...], _: tuple[bytes, ...]) -> None:
        if blocks == plan.block_ids:
            first_copy.set()
            assert failed_fence.wait(timeout=5)
            raise UserStoreDrainError("final fence failed")

    transfer.payload_sizes.side_effect = sizes
    transfer.copy_from_host.side_effect = copy
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(worker.restore_snapshot, plan)
        assert first_copy.wait(timeout=2)
        b = pool.submit(worker.restore_snapshot, other)
        try:
            assert second_sizes.wait(timeout=2)
            failed_fence.set()
            with pytest.raises(UserStoreDrainError, match="final fence failed"):
                a.result(timeout=2)
        finally:
            failed_fence.set()
            resume_second.set()
        with pytest.raises(UserStoreDrainError, match="quarantined"):
            b.result(timeout=2)
    transfer.copy_from_host.assert_called_once_with(plan.block_ids, (b"kk", b"vv"))
    assert worker.successful_restores == worker.restored_bytes == 0


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])  # type: ignore[misc]
def test_interrupted_worker_quarantine_preserves_drain(
    interrupt: type[BaseException],
) -> None:
    worker, _, transfer, plan = _local_worker()
    drain = UserStoreDrainError("final fence failed")
    armed, interrupted = False, False
    enter = type(worker._idle).__enter__

    def fail_copy(_: tuple[int, ...]) -> tuple[bytes, ...]:
        nonlocal armed
        armed = True
        raise drain

    def enter_once(condition: object) -> object:
        nonlocal interrupted
        if condition is worker._idle and armed and not interrupted:
            interrupted = True
            raise interrupt("quarantine lock")
        return enter(condition)

    transfer.copy_to_host.side_effect = fail_copy
    with (
        patch.object(type(worker._idle), "__enter__", enter_once),
        pytest.raises((UserStoreDrainError, KeyboardInterrupt, SystemExit)) as caught,
    ):
        worker.stage_snapshot(plan)
    assert interrupted
    assert caught.value is drain
    transfer.copy_to_host.side_effect = None
    with pytest.raises(UserStoreDrainError, match="quarantined"):
        worker.stage_snapshot(plan)
    transfer.copy_to_host.assert_called_once()
    with pytest.raises(UserStoreDrainError, match="quarantined"):
        worker.close()


@pytest.mark.parametrize("phase", ["admission", "exit"])  # type: ignore[misc]
def test_interrupted_worker_operation_releases_its_slot(phase: str) -> None:
    worker, store, transfer, plan = _local_worker()
    enter = type(worker._idle).__enter__
    leave = type(worker._idle).__exit__
    copied, interrupted = False, False

    def copy(_: tuple[int, ...]) -> tuple[bytes, ...]:
        nonlocal copied
        copied = True
        return b"kk", b"vv"

    def enter_once(condition: object) -> object:
        nonlocal interrupted
        if condition is worker._idle and phase == "exit" and copied and not interrupted:
            interrupted = True
            raise SystemExit("operation exit")
        return enter(condition)

    def leave_once(condition: object, *args: object) -> object:
        nonlocal interrupted
        result = leave(condition, *args)
        if condition is worker._idle and phase == "admission" and not interrupted:
            interrupted = True
            raise SystemExit("operation admission")
        return result

    transfer.copy_to_host.side_effect = copy
    with (
        patch.object(type(worker._idle), "__enter__", enter_once),
        patch.object(type(worker._idle), "__exit__", leave_once),
        pytest.raises(SystemExit, match=f"operation {phase}"),
    ):
        worker.stage_snapshot(plan)
    assert interrupted
    assert copied == (phase == "exit")
    assert not worker._active
    with patch.object(store, "close", wraps=store.close) as close:
        worker.close()
        worker.close()
        close.assert_called_once_with()


def test_interrupted_operation_notification_wakes_both_close_callers() -> None:
    worker, store, transfer, plan = _local_worker()
    copying, release, waiting = Event(), Event(), Event()
    notify = worker._idle.notify_all
    wait_for = worker._idle.wait_for
    close_waiters = 0
    interrupted = False
    failures: list[BaseException] = []

    def copy(_: tuple[int, ...]) -> tuple[bytes, ...]:
        copying.set()
        assert release.wait(timeout=5)
        return b"kk", b"vv"

    def track_wait(predicate: Callable[[], bool]) -> bool:
        nonlocal close_waiters
        close_waiters += 1
        if close_waiters == 2:
            waiting.set()
        return bool(wait_for(predicate))

    def notify_once() -> None:
        nonlocal interrupted
        if not worker._active and not interrupted:
            interrupted = True
            raise KeyboardInterrupt("operation notify")
        notify()

    def close_worker() -> None:
        try:
            worker.close()
        except BaseException as error:
            failures.append(error)

    transfer.copy_to_host.side_effect = copy
    with (
        patch.object(worker._idle, "wait_for", track_wait),
        patch.object(worker._idle, "notify_all", notify_once),
        patch.object(store, "close", wraps=store.close) as close,
        ThreadPoolExecutor(1) as pool,
    ):
        save = pool.submit(worker.stage_snapshot, plan)
        try:
            assert copying.wait(timeout=2)
            closers = [Thread(target=close_worker, daemon=True) for _ in range(2)]
            for caller in closers:
                caller.start()
            assert waiting.wait(timeout=2)
        finally:
            release.set()
        with pytest.raises(KeyboardInterrupt, match="operation notify"):
            save.result(timeout=3)
        for caller in closers:
            caller.join(timeout=1)
        stuck = any(caller.is_alive() for caller in closers)
        if stuck:
            # Release test threads even when the original implementation loses the wakeup.
            with worker._idle:
                notify()
            for caller in closers:
                caller.join(timeout=2)
        assert not stuck
        assert not failures
        close.assert_called_once_with()


def test_interrupted_completion_does_not_release_another_operation() -> None:
    worker, _, _, _ = _local_worker()
    leave = type(worker._idle).__exit__
    armed = False

    def leave_once(condition: object, *args: object) -> object:
        nonlocal armed
        result = leave(condition, *args)
        if condition is worker._idle and armed:
            armed = False
            raise KeyboardInterrupt("released one operation")
        return result

    with worker._operation():
        with (
            patch.object(type(worker._idle), "__exit__", leave_once),
            pytest.raises(KeyboardInterrupt, match="released one operation"),
        ):
            with worker._operation():
                armed = True
        assert worker._active
    assert not worker._active
    worker.close()


def test_interrupted_completion_keeps_original_drain_error() -> None:
    worker, _, _, _ = _local_worker()
    enter = type(worker._idle).__enter__
    drain = UserStoreDrainError("unconfirmed fence")
    armed = False

    def enter_once(condition: object) -> object:
        nonlocal armed
        if condition is worker._idle and armed:
            armed = False
            raise SystemExit("operation completion")
        return enter(condition)

    with (
        patch.object(type(worker._idle), "__enter__", enter_once),
        pytest.raises(UserStoreDrainError, match="unconfirmed fence") as caught,
    ):
        with worker._operation():
            armed = True
            raise drain
    assert caught.value is drain
    assert not worker._active


def test_close_can_resume_after_interrupt_waiting_for_active_save() -> None:
    worker, store, transfer, plan = _local_worker()
    entered, release, closed = Event(), Event(), Event()
    failures: list[BaseException] = []

    def copy(_: tuple[int, ...]) -> tuple[bytes, ...]:
        entered.set()
        assert release.wait(timeout=5)
        return b"kk", b"vv"

    def retry_close() -> None:
        try:
            worker.close()
        except BaseException as error:
            failures.append(error)
        finally:
            closed.set()

    transfer.copy_to_host.side_effect = copy
    with patch.object(store, "close", wraps=store.close) as close, ThreadPoolExecutor(1) as pool:
        save = pool.submit(worker.stage_snapshot, plan)
        try:
            assert entered.wait(timeout=2)
            with (
                patch.object(worker._idle, "wait_for", side_effect=KeyboardInterrupt),
                pytest.raises(KeyboardInterrupt),
            ):
                worker.close()
            close.assert_not_called()
        finally:
            release.set()
        assert save.result(timeout=3).success
        assert not worker.stage_snapshot(plan).success
        retry = Thread(target=retry_close, daemon=True)
        retry.start()
        assert closed.wait(timeout=2), "no caller could finish teardown"
        assert not failures
        retry.join(timeout=2)
        worker.close()
        close.assert_called_once_with()


def test_interrupt_notifying_close_waiters_never_repeats_teardown() -> None:
    worker, store, _, _ = _worker()
    notify = worker._idle.notify_all
    interrupted = Event()

    def notify_once() -> None:
        if store.close.called and not interrupted.is_set():
            interrupted.set()
            raise KeyboardInterrupt("notify")
        notify()

    with patch.object(worker._idle, "notify_all", notify_once):
        with pytest.raises(KeyboardInterrupt, match="notify"):
            worker.close()
    with pytest.raises(SnapshotStoreError, match="notify"):
        worker.close()
    store.close.assert_called_once_with()
