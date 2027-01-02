# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import gc
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from threading import Event, Thread
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock, patch
from weakref import ref

import pytest

from tests.helpers import onerec_npu
from vllm_gr.v1.distributed.kv_transfer.user_store import worker as worker_module
from vllm_gr.v1.distributed.kv_transfer.user_store.backends import (
    local_host,
    mooncake_store,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
    SnapshotKey,
    SnapshotLoadPlan,
    SnapshotManifest,
    SnapshotSavePlan,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.setup import (
    UserStoreConfig,
    create_user_store_worker,
    read_user_store_config,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.store import (
    CloseOutcome,
    SnapshotCatalog,
    SnapshotStoreError,
    UserStoreDrainError,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _manifest(generation: str) -> SnapshotManifest:
    digest = sha256(b"history").hexdigest()
    key = SnapshotKey("test", None, "user", "v1", 4, digest)
    return SnapshotManifest(key, generation, 4, 2, "layout", (7,), (digest,))


def test_catalog_reset_clears_fences_and_preserves_history_binding() -> None:
    catalog = SnapshotCatalog(max_history_bindings=1)
    published = _manifest("published")
    assert not catalog.commit(replace(published, key=replace(published.key, uid="")), 0)
    version = published.key.version_key
    pending = replace(
        published, key=replace(published.key, history_version="pending"), generation="pending"
    )
    pending_epoch = catalog.epoch(pending.key.version_key)
    assert catalog.commit(published, catalog.epoch(version))
    assert not catalog.can_admit_history(pending.key)
    assert not catalog.commit(pending, pending_epoch)
    assert catalog.invalidate(pending.key.version_key, fence_pending_save=True) is None

    assert catalog.clear() == ("published",)
    assert not catalog._epochs
    assert not catalog.commit(pending, pending_epoch)
    assert not catalog.commit(pending, catalog.epoch(pending.key.version_key))
    assert catalog.lookup(published.key) is None
    conflicting = replace(published.key, history_digest=sha256(b"different").hexdigest())
    assert not catalog.matches_history(conflicting)
    assert catalog.commit(replace(published, generation="refilled"), catalog.epoch(version))


def test_local_store_capacity_preserves_committed_payloads() -> None:
    store = local_host.LocalHostSnapshotStore(4)
    store.batch_put("first", (b"a", b"bc"))
    with pytest.raises(SnapshotStoreError, match="capacity"):
        store.batch_put("second", (b"de",))
    assert store.batch_get("first", (1, 2)) == (b"a", b"bc")
    with pytest.raises(SnapshotStoreError, match="missing"):
        store.batch_get("second", (2,))
    with pytest.raises(SnapshotStoreError, match="sizes"):
        store.batch_get("first", (2, 1))

    store.discard("first")
    store.batch_put("second", (b"de",))
    assert store.batch_get("second", (2,)) == (b"de",)
    store.close()
    with pytest.raises(SnapshotStoreError, match="closed"):
        store.batch_get("second", (2,))


def _worker(transfer: Mock, **options: object) -> worker_module.UserStoreWorker:
    config = Mock(
        kv_connector="UserStoreConnector",
        kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config=dict(max_snapshot_bytes=2048, **options),
    )
    parsed = read_user_store_config(config)
    assert parsed
    return create_user_store_worker(parsed, transfer)


@pytest.fixture  # type: ignore[misc]
def mooncake_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[SimpleNamespace]:
    clock, attempted = [100.0], Event()
    monkeypatch.setattr(mooncake_store, "monotonic", lambda: clock[0])
    methods = (
        "setup close register_buffer unregister_buffer remove get_size "
        "batch_get_replica_desc "
        "batch_put_from_multi_buffers batch_get_into_multi_buffers"
    )
    client = Mock(spec=methods.split())
    client.setup.return_value = client.close.return_value = 0
    client.register_buffer.return_value = client.unregister_buffer.return_value = 0
    sdk = ModuleType("mooncake.store")
    sdk.MooncakeDistributedStore = lambda: client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", ModuleType("mooncake"))
    monkeypatch.setitem(sys.modules, "mooncake.store", sdk)
    config = tmp_path / "store.json"
    settings = dict(
        metadata_server="P2PHANDSHAKE",
        master_server_address="127.0.0.1:50051",
        global_segment_size="2MB",
        local_buffer_size="1MB",
        protocol="tcp",
        kv_lease_ttl_ms=11000,
    )
    config.write_text(json.dumps(settings))
    objects: set[str] = set()
    statuses: dict[str, int | Exception] = {}
    calls: list[str] = []

    def remove(key: str, force: bool) -> int:
        assert not force and not client.close.called
        calls.append(key)
        status = statuses.get(key, 0 if key in objects else -704)
        attempted.set()
        if isinstance(status, Exception):
            raise status
        if status in (0, -704):
            objects.discard(key)
        return status

    def advance(now: float) -> None:
        with store._retry_condition:
            clock[0] = now
            attempted.clear()
            store._retry_condition.notify()
        assert attempted.wait(timeout=2)
        with store._lock:
            assert not client.close.called

    client.remove.side_effect = remove
    put = client.batch_put_from_multi_buffers
    get = client.batch_get_into_multi_buffers

    def save(keys: list[str], *_: object) -> list[int]:
        objects.update(keys)
        return [0] * len(keys)

    put.side_effect = save
    get.return_value = [4, 4]
    transfer = Mock(layout_id="layout")
    transfer.device_regions.return_value = {(100, 16), (200, 16)}
    transfer.payload_sizes.return_value = (4, 4)
    transfer.page_addresses.side_effect = lambda ids: [
        [base + 2 * i for i in ids] for base in (100, 200)
    ]
    worker = _worker(
        transfer, store_backend="mooncake_store", config_path=str(config), trust_mooncake_store=True
    )
    store = worker.store
    assert isinstance(store, mooncake_store.MooncakeSnapshotStore)
    assert worker.max_snapshot_bytes == 2048
    plan = SnapshotSavePlan("r", "op", _manifest("g").key, "g", 4, 2, (3, 1))
    try:
        yield SimpleNamespace(
            worker=worker,
            store=store,
            plan=plan,
            transfer=transfer,
            client=client,
            put=put,
            get=get,
            calls=calls,
            statuses=statuses,
            objects=objects,
            advance=advance,
            clock=clock,
        )
    finally:
        statuses.clear()
        clock[0] += 60
        if not client.close.called:
            worker.close()
        client.close.assert_called_once()


@pytest.fixture  # type: ignore[misc]
def ready(mooncake_client: SimpleNamespace) -> SimpleNamespace:
    m = mooncake_client
    m.worker.register_kv_caches({})
    saved = m.worker.stage_snapshot(m.plan)
    assert saved.success and saved.manifest and saved.manifest.digests is None
    assert SnapshotCatalog().commit(saved.manifest, 0)
    m.read = SnapshotLoadPlan("r2", "load", saved.manifest, (2, 4))
    m.keys = m.put.call_args.args[0]
    m.client.batch_get_replica_desc.return_value = {k: [_memory_replica(4)] for k in m.keys}
    assert set(m.keys) == m.objects and len(m.objects) == 2
    return m


def test_local_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mooncake.store", None)
    monkeypatch.setitem(sys.modules, "vllm_gr.platforms.npu.gr.user_store_transfer", None)
    worker = _worker(Mock(), store_backend="local_host", capacity_bytes=1024)
    store = worker.store
    assert isinstance(store, local_host.LocalHostSnapshotStore)
    assert worker.max_snapshot_bytes == 1024
    store.batch_put("g", (b"a", b"bc"))
    for sizes in ((1,), (1, 2, 3), (2, 1), (1, 3), (True, 2)):
        with pytest.raises(SnapshotStoreError):
            store.batch_get("g", sizes)
    assert store.batch_get("g", (1, 2)) == (b"a", b"bc")
    assert store.discard("g")
    worker.close()
    with pytest.raises(SnapshotStoreError):
        store.batch_put("g", (b"a",))
    with pytest.raises(SnapshotStoreError):
        store.discard("g")


def test_mooncake_direct_round_trip(ready: SimpleNamespace) -> None:
    m = ready
    assert m.client.setup.call_args.args[2:4] == (2 * 1024**2, 1024**2)
    assert m.client.register_buffer.call_count == 2
    for sizes in ((4,), (4, 4, 4), (2, 6), (4, 2), (True, 4)):
        with pytest.raises(SnapshotStoreError):
            m.store.transfer_pages("g", (2, 4), sizes, write=False)
    assert not m.worker.stage_snapshot(m.plan).success
    local = replace(m.read.manifest, store_backend="local_host", digests=("a" * 64,) * 2)
    assert not m.worker.restore_snapshot(replace(m.read, manifest=local)).success
    assert not SnapshotCatalog().commit(replace(local, digests=None), 0)
    m.get.assert_not_called()
    assert m.worker.restore_snapshot(m.read).success
    m.put.assert_called_once_with(m.keys, [[106, 102], [206, 202]], [[2, 2], [2, 2]])
    m.get.assert_called_once_with(m.keys, [[104, 108], [204, 208]], [[2, 2], [2, 2]])
    m.transfer.copy_to_host.assert_not_called()
    m.transfer.copy_from_host.assert_not_called()
    assert m.transfer.drain.call_count == 4
    m.transfer.page_addresses.return_value = [[400, 401], [200, 201]]
    m.transfer.page_addresses.side_effect = None
    assert not m.worker.restore_snapshot(m.read).success
    assert m.get.call_count == 1
    m.worker.close()
    assert [c.args[0] for c in m.client.unregister_buffer.call_args_list] == [100, 200]
    assert not m.worker.stage_snapshot(m.plan).success
    assert not m.worker.restore_snapshot(m.read).success
    with pytest.raises(SnapshotStoreError, match="closed"):
        m.worker.discard("g")
    m.worker.close()


def test_key_order(ready: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mooncake_store, "_object_key", lambda gen, i: ready.keys[1 - i])
    assert not ready.worker.restore_snapshot(ready.read).success
    ready.get.assert_not_called()


def test_registration_rejects_overlap_before_sdk(mooncake_client: SimpleNamespace) -> None:
    m = mooncake_client
    m.transfer.device_regions.return_value = {(100, 16), (108, 16)}
    with pytest.raises(SnapshotStoreError, match="overlapping"):
        m.worker.register_kv_caches({})
    m.client.register_buffer.assert_not_called()
    m.client.unregister_buffer.assert_not_called()
    assert not m.store._uncertain and not m.store._registered and m.store._transfer is None
    assert not m.worker.stage_snapshot(m.plan).success
    m.put.assert_not_called()


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])  # type: ignore[misc]
def test_registration_interrupt_retains_unconfirmed_regions(
    mooncake_client: SimpleNamespace, interrupt: type[BaseException]
) -> None:
    m = mooncake_client
    error = interrupt()
    m.client.register_buffer.side_effect = [0, error]
    with pytest.raises(UserStoreDrainError) as caught:
        m.worker.register_kv_caches({})
    assert caught.value.__cause__ is error
    assert m.worker._unsafe and m.store._uncertain
    assert set(m.store._registered) == {100, 200}
    with pytest.raises(UserStoreDrainError):
        m.worker.close()
    m.client.unregister_buffer.assert_not_called()
    assert m.store._transfer is m.transfer
    m.client.close.assert_called_once_with()


@pytest.mark.parametrize("outcome", ["exception", "sdk-status", "malformed"])  # type: ignore[misc]
def test_registration_uncertain_result_retains_attempted_region(
    mooncake_client: SimpleNamespace, outcome: str
) -> None:
    m = mooncake_client
    registered: set[int] = set()

    def register(addr: int, _: int) -> int | None:
        registered.add(addr)
        if addr == 100:
            return 0
        if outcome == "exception":
            raise MemoryError("SDK registration bookkeeping")
        return -600 if outcome == "sdk-status" else None

    def unregister(addr: int) -> int:
        registered.remove(addr)
        return 0

    m.client.register_buffer.side_effect = register
    m.client.unregister_buffer.side_effect = unregister
    with pytest.raises(UserStoreDrainError) as error:
        m.worker.register_kv_caches({})
    if outcome == "exception":
        assert isinstance(error.value.__cause__, MemoryError)
    assert m.worker._unsafe and m.store._uncertain
    assert set(m.store._registered) == registered == {100, 200}
    assert m.store._transfer is m.transfer
    with pytest.raises(UserStoreDrainError):
        m.worker.stage_snapshot(m.plan)
    m.put.assert_not_called()
    for close in (m.worker.close, m.worker.close):
        with pytest.raises(UserStoreDrainError):
            close()
    m.client.unregister_buffer.assert_not_called()
    m.client.close.assert_called_once_with()


def test_interrupted_mooncake_quarantine_keeps_primary_drain(ready: SimpleNamespace) -> None:
    m = ready
    condition = m.store._retry_condition
    enter = type(condition).__enter__
    failure = UserStoreDrainError("adapter fence")
    interrupted = False

    def enter_once(lock: Any) -> Any:
        nonlocal interrupted
        if lock is condition and not interrupted:
            interrupted = True
            raise KeyboardInterrupt("Store quarantine lock")
        return enter(lock)

    m.transfer.register_kv_caches.side_effect = failure
    with (
        patch.object(type(condition), "__enter__", enter_once),
        pytest.raises(UserStoreDrainError, match="adapter fence") as caught,
    ):
        m.worker.register_kv_caches({})
    assert interrupted and caught.value is failure
    assert m.worker._unsafe and m.store._uncertain and m.store._transfer is m.transfer
    with pytest.raises(UserStoreDrainError, match="quarantined"):
        m.worker.close()
    m.client.unregister_buffer.assert_not_called()
    m.client.close.assert_called_once_with()


@pytest.mark.parametrize(
    "status,reason",
    [
        (-704, "missing"),
        (1, "corrupt"),
        (5, "corrupt"),
        (-801, "corrupt"),
        (-702, None),
        (-707, None),
    ],
)  # type: ignore[misc]
def test_partial_read(ready: SimpleNamespace, status: int, reason: str | None) -> None:
    m = ready
    m.get.return_value = [4, status]
    result = m.worker.restore_snapshot(m.read)
    assert not result.success and result.load_failure == reason
    assert m.transfer.drain.call_count == 4
    if reason is None:
        m.get.return_value = [4, 4]
        assert m.worker.restore_snapshot(m.read).success


@pytest.mark.parametrize("statuses", [[-600, 0], [0, -600], [0, 1]])  # type: ignore[misc]
def test_partial_write(ready: SimpleNamespace, statuses: list[int]) -> None:
    m = ready
    m.put.side_effect = None
    m.put.return_value = statuses
    partial = [mooncake_store._object_key("partial", i) for i in range(2)]
    m.objects.update(partial)
    m.statuses[partial[1]] = -901
    assert not m.worker.stage_snapshot(replace(m.plan, generation="partial")).success
    assert m.calls == partial and m.store._objects["partial"] == {partial[1]: -901}
    with pytest.raises(SnapshotStoreError):
        m.store.transfer_pages("partial", (1, 2), (4, 4), write=False)
    m.get.assert_not_called()
    m.statuses.clear()
    m.advance(102)
    assert m.store.discard("partial") and set(m.keys) == m.objects
    assert m.worker.restore_snapshot(m.read).success


def _memory_replica(length: int) -> SimpleNamespace:
    return SimpleNamespace(
        is_memory_replica=lambda: True,
        get_memory_descriptor=lambda: SimpleNamespace(
            buffer_descriptor=SimpleNamespace(size=length)
        ),
    )


@pytest.mark.parametrize(("length", "status"), [(3, -800), (5, -600)])  # type: ignore[misc]
def test_mooncake_replica_length_mismatch_fails_before_dma(
    ready: SimpleNamespace, length: int, status: int
) -> None:
    m = ready
    m.client.batch_get_replica_desc.return_value[m.keys[1]] = [_memory_replica(length)]
    m.get.return_value = [4, status]
    m.transfer.drain.reset_mock()

    receipt = m.worker.restore_snapshot(m.read)
    assert not receipt.success and receipt.load_failure == "corrupt"
    m.client.batch_get_replica_desc.assert_called_once_with(m.keys)
    m.get.assert_not_called()
    m.transfer.drain.assert_not_called()

    m.client.batch_get_replica_desc.return_value[m.keys[1]] = [_memory_replica(4)]
    m.get.return_value = [4, 4]
    assert m.worker.restore_snapshot(m.read).success


@pytest.mark.parametrize("lengths", [(3, 4), (4, 3), (5, 4), (4, 0)])  # type: ignore[misc]
def test_mooncake_mixed_replica_lengths_do_not_prove_corruption(
    ready: SimpleNamespace, lengths: tuple[int, int]
) -> None:
    m = ready
    descriptors = m.client.batch_get_replica_desc.return_value
    descriptors[m.keys[1]] = [_memory_replica(n) for n in lengths]
    m.get.return_value = [4, -800]
    failed = m.worker.restore_snapshot(m.read)
    assert not failed.success and failed.load_failure is None
    m.get.assert_not_called()
    descriptors[m.keys[1]] = [_memory_replica(4)]
    m.get.return_value = [4, 4]
    assert m.worker.restore_snapshot(m.read).success


@pytest.mark.parametrize("status", [-900, -901])  # type: ignore[misc]
@pytest.mark.parametrize("shape", ["empty", "partial", "no-replica", "exception"])  # type: ignore[misc]
def test_master_outage_stops_before_data_get(
    ready: SimpleNamespace, shape: str, status: int
) -> None:
    m = ready
    query = m.client.batch_get_replica_desc
    healthy = query.return_value
    if shape == "exception":
        query.side_effect = TimeoutError("master unavailable")
    else:
        query.return_value = {} if shape == "empty" else {m.keys[0]: healthy[m.keys[0]]}
        if shape == "no-replica":
            query.return_value[m.keys[1]] = []
    m.client.get_size.return_value = status
    m.get.return_value = [status, status]
    m.transfer.drain.reset_mock()
    failed = m.worker.restore_snapshot(m.read)
    assert not failed.success and failed.load_failure is None
    m.get.assert_not_called()
    m.transfer.drain.assert_not_called()
    assert not m.store._uncertain

    query.side_effect = None
    query.return_value = healthy
    m.get.return_value = [4, 4]
    assert m.worker.restore_snapshot(m.read).success
    m.get.assert_called_once()


@pytest.mark.parametrize("status", [-900, -901])  # type: ignore[misc]
def test_get_batch_query_failure_allows_retry(ready: SimpleNamespace, status: int) -> None:
    m = ready
    m.transfer.drain.reset_mock()
    m.get.return_value = [status] * len(m.keys)
    failed = m.worker.restore_snapshot(m.read)
    assert not failed.success and failed.load_failure is None
    assert failed.error and str(status) in failed.error
    m.client.batch_get_replica_desc.assert_called_once_with(m.keys)
    m.get.assert_called_once()
    m.client.get_size.assert_not_called()
    assert m.transfer.drain.call_count == 2
    assert not m.store._uncertain and not m.worker._unsafe
    assert m.worker.successful_restores == m.worker.restored_bytes == 0
    assert not m.calls

    m.get.return_value = [4, 4]
    assert m.worker.restore_snapshot(replace(m.read, request_id="next")).success
    assert m.get.call_count == 2 and m.worker.successful_restores == 1
    m.worker.close()
    assert m.client.unregister_buffer.call_count == 2
    m.client.close.assert_called_once_with()


@pytest.mark.parametrize("after", [False, True])  # type: ignore[misc]
def test_get_query_failure_cannot_override_failed_fence(
    ready: SimpleNamespace, after: bool
) -> None:
    m = ready
    m.get.return_value = [-901, -901]
    error = UserStoreDrainError("device lost")
    m.transfer.drain.side_effect = [None, error] if after else [error]
    with pytest.raises(UserStoreDrainError, match="device lost"):
        m.worker.restore_snapshot(m.read)
    assert m.get.call_count == int(after)
    with pytest.raises(UserStoreDrainError):
        m.worker.close()
    m.client.unregister_buffer.assert_not_called()


@pytest.mark.parametrize("probe", [-704, -703, 0, 4, -901, False, None, TimeoutError()])  # type: ignore[misc]
@pytest.mark.parametrize("empty_read", [False, True])  # type: ignore[misc]
def test_missing_object_requires_status_preserving_lookup(
    ready: SimpleNamespace, probe: object, empty_read: bool
) -> None:
    m = ready
    if empty_read:
        m.get.return_value = [4, 0]
    else:
        del m.client.batch_get_replica_desc.return_value[m.keys[1]]
    check = m.client.get_size
    check.side_effect = probe if isinstance(probe, Exception) else None
    check.return_value = probe
    receipt = m.worker.restore_snapshot(m.read)
    check.assert_called_once_with(m.keys[1])
    assert m.get.call_count == int(empty_read)
    assert not receipt.success and not m.store._uncertain
    assert receipt.load_failure == ("missing" if probe == -704 else None)
    if probe != -704:
        m.client.batch_get_replica_desc.return_value[m.keys[1]] = [_memory_replica(4)]
        m.get.return_value = [4, 4]
        assert m.worker.restore_snapshot(m.read).success


@pytest.mark.parametrize("reply", [[-1701, -1701], [0, -1701], [-1700, -1701]])  # type: ignore[misc]
def test_unregistered_tenant_rejects_only_the_new_write(
    ready: SimpleNamespace, reply: list[int]
) -> None:
    m = ready

    def reject(keys: list[str], *_: object) -> list[int]:
        m.objects.update(key for key, status in zip(keys, reply) if status == 0)
        return reply

    m.put.side_effect = reject
    result = m.worker.stage_snapshot(replace(m.plan, generation="rejected"))
    assert (
        not result.success and result.manifest is None and result.error and "-1701" in result.error
    )
    assert m.calls == [mooncake_store._object_key("rejected", i) for i in range(2)]
    assert m.objects == set(m.keys) and "rejected" not in m.store._objects
    assert m.worker.restore_snapshot(m.read).success


@pytest.mark.parametrize("status", [-1700, -700], ids=["quota", "invalid-write"])  # type: ignore[misc]
def test_confirmed_put_failure_rolls_back_partial_write(
    ready: SimpleNamespace, status: int
) -> None:
    m = ready

    def partial_put(keys: list[str], *_: object) -> list[int]:
        m.objects.add(keys[0])
        return [0, status]

    m.put.side_effect = partial_put
    result = m.worker.stage_snapshot(replace(m.plan, generation="partial"))
    assert not result.success and result.manifest is None
    assert result.error and str(status) in result.error
    assert m.calls == [mooncake_store._object_key("partial", i) for i in range(2)]
    assert "partial" not in m.store._objects and "partial" not in m.store._readable_sizes
    assert m.objects == set(m.keys)
    assert m.worker.restore_snapshot(m.read).success
    m.get.assert_called_once()
    m.worker.close()
    m.client.close.assert_called_once()
    assert not m.store._registered


@pytest.mark.parametrize(  # type: ignore[misc]
    ("write", "reply"),
    [
        (write, reply)
        for write in (True, False)
        for reply in (
            [],
            [0],
            [0, False],
            [-800, 0],
            [-9999, 0],
            [-707, -1700],
            [-707, -800],
            [-700, -800],
            [-1700, -800],
            [-1701, -800],
            [-901, -800],
            TimeoutError(),
        )
    ]
    + [
        (False, reply)
        for reply in ([-900, -901], [4, -900], [-901, 0], [-901], [-900, False], [-800, -800])
    ],
)
def test_unknown_completion_quarantines_pages(
    ready: SimpleNamespace, write: bool, reply: object
) -> None:
    m = ready
    call = m.put if write else m.get
    call.side_effect = reply if isinstance(reply, Exception) else None
    call.return_value = reply
    with pytest.raises(UserStoreDrainError):
        if write:
            m.worker.stage_snapshot(replace(m.plan, generation="partial"))
        else:
            m.worker.restore_snapshot(m.read)
    with pytest.raises(UserStoreDrainError):
        m.worker.restore_snapshot(m.read)
    with pytest.raises(UserStoreDrainError):
        m.worker.close()
    m.client.unregister_buffer.assert_not_called()
    if write:
        assert not m.calls
        m.get.assert_not_called()
        assert len(m.store._objects["partial"]) == 2


@pytest.mark.parametrize("omitted_index", [0, 1])  # type: ignore[misc]
@pytest.mark.parametrize("length", [3, 4])  # type: ignore[misc]
def test_partial_metadata_preserves_confirmed_corruption(
    ready: SimpleNamespace, omitted_index: int, length: int
) -> None:
    m = ready
    omitted = m.keys[omitted_index]
    present = m.keys[1 - omitted_index]
    m.client.batch_get_replica_desc.return_value = {present: [_memory_replica(length)]}
    m.client.get_size.return_value = -703
    result = m.worker.restore_snapshot(m.read)
    assert not result.success
    assert result.load_failure == ("corrupt" if length == 3 else None)
    m.get.assert_not_called()
    if length == 3:
        m.client.get_size.assert_not_called()
    else:
        m.client.get_size.assert_called_once_with(omitted)
    m.client.batch_get_replica_desc.return_value = {k: [_memory_replica(4)] for k in m.keys}
    assert m.worker.restore_snapshot(m.read).success
    assert m.worker.successful_restores == 1 and m.worker.restored_bytes == 8


def test_bulk_reset_reclaims_each_key_once_without_per_key_scans(
    ready: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = ready
    for index in range(2047):
        assert m.worker.stage_snapshot(replace(m.plan, generation=f"g{index}")).success
    pending = set(m.objects)
    assert len(pending) == 4096
    m.statuses.update(dict.fromkeys(pending, -706))
    # Drive the same retry loop synchronously after all leases expire.
    monkeypatch.setattr(Thread, "start", lambda self: None)
    for generation in tuple(m.store._objects):
        assert not m.worker.discard(generation)
    m.statuses.clear()
    m.calls.clear()
    m.clock[0] += 12
    tracked = m.store._deferred
    with patch.object(m.store, "_deferred", wraps=tracked) as inventory:
        inventory.get.side_effect = tracked.get
        inventory.pop.side_effect = tracked.pop
        inventory.__getitem__.side_effect = tracked.__getitem__
        inventory.__len__.side_effect = tracked.__len__
        m.store._retry_discards()
        assert inventory.items.call_count < 16
    assert not tracked and not m.objects
    assert len(m.calls) == len(pending) and set(m.calls) == pending


def test_repeated_discard_bounds_stale_deadlines(ready: SimpleNamespace) -> None:
    m = ready
    m.statuses[m.keys[0]] = -901
    assert not m.worker.discard("g")
    deadline = m.store._deferred["g", m.keys[0]]
    for _ in range(255):
        assert not m.worker.discard("g")
    assert m.calls == m.keys
    assert len(m.store._deadlines) == 1
    assert m.store._deferred["g", m.keys[0]] is deadline
    m.statuses.clear()
    m.advance(102)
    assert not m.store._deferred and not m.objects


@pytest.fixture  # type: ignore[misc]
def retry_log(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> Iterator[pytest.LogCaptureFixture]:
    logger = mooncake_store.logger
    caplog.set_level(logging.INFO, logger=logger.name)
    monkeypatch.setattr(logger, "propagate", False)
    logger.addHandler(caplog.handler)
    try:
        yield caplog
    finally:
        logger.removeHandler(caplog.handler)


def test_mooncake_discard_waits_for_lease_without_another_step(
    ready: SimpleNamespace, retry_log: pytest.LogCaptureFixture
) -> None:
    m = ready
    first, second = m.keys
    m.statuses[first] = -706
    assert not m.store.discard("g")
    assert m.calls == [first, second] and m.objects == {first}
    assert "status=-706 retry_in_ms=11100" in retry_log.text
    assert not m.worker.restore_snapshot(m.read).success
    m.get.assert_not_called()
    m.clock[0] = 111.0
    assert not m.store.discard("g") and m.calls == m.keys
    m.statuses.clear()
    m.advance(111.2)
    assert not m.objects and not m.store._objects
    assert m.calls == [first, second, first] and "discard completed generation=g" in retry_log.text


@pytest.mark.parametrize("status", [-901, TimeoutError(), -704])  # type: ignore[misc]
def test_deferred_delete_recovers_before_close(
    ready: SimpleNamespace, status: int | Exception
) -> None:
    m = ready
    key = m.keys[0]
    m.statuses[key] = -706
    assert not m.store.discard("g")
    m.statuses[key] = status
    m.advance(112)
    if status != -704:
        assert key in m.objects
        m.statuses.clear()
        m.advance(124)
    assert m.calls == m.keys + [key] * (1 if status == -704 else 2)
    assert not m.objects and not m.store._objects


def test_mooncake_discards_mixed_failures_per_key(ready: SimpleNamespace) -> None:
    m = ready
    leased, failed = m.keys
    m.statuses.update({leased: -706, failed: -901})
    for _ in range(2):
        assert not m.store.discard("g")
    assert m.calls == [leased, failed]
    m.advance(102)
    assert m.calls == [leased, failed, failed]
    del m.statuses[leased]
    m.advance(105)
    m.advance(112)
    assert m.objects == {failed} and m.calls[-1] == leased
    m.statuses.clear()
    m.objects.remove(failed)
    assert not m.store.discard("g")
    assert m.worker.stage_snapshot(replace(m.plan, generation="next")).success
    assert m.store.discard("g") and m.calls[-1] == failed


@pytest.mark.parametrize("last_status", [-706, -901])  # type: ignore[misc]
def test_mooncake_discard_stops_after_two_delayed_attempts(
    ready: SimpleNamespace, retry_log: pytest.LogCaptureFixture, last_status: int
) -> None:
    m = ready
    key = m.keys[0]
    m.statuses[key] = -706
    assert not m.store.discard("g")
    thread = m.store._retry_thread
    m.advance(112)
    m.statuses[key] = last_status
    m.advance(124)
    thread.join(timeout=2)
    assert not thread.is_alive() and m.calls == m.keys + [key, key]
    assert "delayed discard failed" in retry_log.text and str(last_status) in retry_log.text
    assert m.store._objects["g"] == {key: last_status}
    assert not m.store.discard("g")
    assert m.store._retry_thread is None and len(m.calls) == 4


def test_failed_rollbacks_are_bounded_and_recover(
    ready: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = ready
    monkeypatch.setattr(mooncake_store, "_MAX_CLEANUP_KEYS", 8, raising=False)
    m.put.side_effect = None
    m.put.return_value = [0, -1700]
    m.client.remove.side_effect = None
    m.client.remove.return_value = -901
    m.put.reset_mock()
    for i in range(1000):
        generation = f"partial-{i}"
        failed = m.worker.stage_snapshot(replace(m.plan, generation=generation))
        assert not failed.success and not failed.manifest
        if i < 4:
            for _ in range(3):
                assert not m.worker.discard(generation)
    m.client.remove.return_value = 0
    assert m.put.call_count == 4 and len(m.store._objects) == 5
    assert sum(map(len, m.store._objects.values())) == 10
    assert m.worker.restore_snapshot(m.read).success
    assert set(m.store._readable_sizes) == {"g"}
    # Exhaust both delayed attempts, then recover on admission without an engine step.
    retried = Event()
    pending: set[str] = set()

    def unavailable(key: str, force: bool) -> int:
        pending.discard(key)
        if not pending:
            retried.set()
        return -901

    m.client.remove.side_effect = unavailable
    for _ in range(2):
        with m.store._retry_condition:
            pending.update(key for _, key in m.store._deferred)
            retried.clear()
            m.clock[0] += 20
            m.store._retry_condition.notify()
        assert retried.wait(timeout=3)
    with m.store._lock:
        m.clock[0] += 20
        m.client.remove.side_effect = None
    m.put.return_value = [0, 0]
    assert m.worker.stage_snapshot(replace(m.plan, generation="new")).success
    assert set(m.store._objects) == {"g", "new"}
    assert all(call.args[0] not in m.keys for call in m.client.remove.call_args_list)


def test_oversized_layout_can_write_without_an_existing_backlog(
    ready: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = ready
    monkeypatch.setattr(mooncake_store, "_MAX_CLEANUP_KEYS", 1, raising=False)
    assert m.worker.stage_snapshot(replace(m.plan, generation="second")).success
    m.statuses[m.keys[0]] = -706
    assert not m.worker.discard("g")
    blocked = m.worker.stage_snapshot(replace(m.plan, generation="third"))
    assert not blocked.success and blocked.error and "backlog" in blocked.error
    assert m.put.call_count == 2
    m.statuses.clear()
    m.advance(112)
    assert m.worker.stage_snapshot(replace(m.plan, generation="third")).success


def test_rollback_rpc_error_retries_without_another_step(ready: SimpleNamespace) -> None:
    m = ready
    m.put.side_effect = None
    m.put.return_value = [0, -1700]
    first = mooncake_store._object_key("failed", 0)
    m.statuses[first] = -901
    assert not m.worker.stage_snapshot(replace(m.plan, generation="failed")).success
    m.statuses.clear()
    m.advance(102)
    assert set(m.store._objects) == {"g"} and m.calls.count(first) == 2


@pytest.mark.parametrize("elapsed", [0.0, 9.8, 10.1])  # type: ignore[misc]
def test_default_lease_after_get_allows_clean_worker_shutdown(
    ready: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, elapsed: float
) -> None:
    m = ready
    m.store._lease_retry_ms = 10_000 + mooncake_store._LEASE_RETRY_MARGIN_MS
    assert m.worker.restore_snapshot(m.read).success
    end = m.clock[0] + 10
    m.clock[0] += elapsed
    started = m.clock[0]

    def remove(key: str, force: bool) -> int:
        assert not force
        if m.clock[0] < end:
            return -706
        m.objects.remove(key)
        return 0

    def advance(delay: float) -> None:
        m.clock[0] += delay

    monkeypatch.setattr(mooncake_store, "sleep", advance)
    m.client.remove.side_effect = remove
    with patch.object(logging.getLogger(f"vllm.{worker_module.__name__}"), "warning") as warning:
        m.worker.close()
        assert warning.called == (elapsed == 0)
        if elapsed == 0:
            summary = str(warning.call_args.args[1])
            assert "2 keys remaining" in summary and "status=-706" in summary
            assert m.keys[0] in summary and m.keys[1] not in summary
    assert len(m.objects) == (2 if elapsed == 0 else 0)
    assert m.clock[0] - started <= 1.0
    assert m.client.remove.call_count == (2 if elapsed > 10 else 4)
    assert m.client.unregister_buffer.call_count == 2
    assert m.store._transfer is None and not m.store._registered
    m.worker.close()
    m.client.close.assert_called_once()


def test_remote_lease_leftovers_do_not_retain_closed_worker(
    ready: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = ready
    m.statuses.update(dict.fromkeys(m.keys, -706))
    monkeypatch.setattr(mooncake_store, "sleep", lambda _: None)

    def close_worker() -> ref[worker_module.UserStoreWorker]:
        closing = worker_module.UserStoreWorker(m.store, m.transfer)
        closing.close()
        return ref(closing)

    closed = close_worker()
    gc.collect()
    assert closed() is None
    assert m.store._closed and not m.store._registered and m.store._transfer is None
    assert m.objects == set(m.keys)
    m.client.close.assert_called_once()


@pytest.mark.parametrize("unsafe", ["unregister", "dma"])  # type: ignore[misc]
@pytest.mark.parametrize("exception", [False, True])  # type: ignore[misc]
def test_drain_error_survives_sdk_close_failure(
    ready: SimpleNamespace, unsafe: str, exception: bool
) -> None:
    m = ready
    if unsafe == "unregister":
        m.client.unregister_buffer.side_effect = [-1, 0]
    else:
        m.get.return_value = [4, -800]
        with pytest.raises(UserStoreDrainError):
            m.worker.restore_snapshot(m.read)
    if exception:
        m.client.close.side_effect = RuntimeError("close raised")
    else:
        m.client.close.return_value = -1
    with pytest.raises(UserStoreDrainError) as caught:
        m.worker.close()
    assert any("SDK close" in note for note in caught.value.__notes__)
    assert m.store._registered and m.store._transfer is m.transfer
    with pytest.raises(UserStoreDrainError):
        m.worker.close()
    m.client.close.assert_called_once()


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])  # type: ignore[misc]
@pytest.mark.parametrize("stage", ["dma", "unregister", "close"])  # type: ignore[misc]
def test_interrupted_cleanup_preserves_drain_error(
    ready: SimpleNamespace, stage: str, interrupt: type[BaseException]
) -> None:
    m = ready
    if stage == "dma":
        m.get.return_value = [4, -800]
        with pytest.raises(UserStoreDrainError):
            m.worker.restore_snapshot(m.read)
    else:
        m.client.unregister_buffer.side_effect = [
            -1,
            interrupt("cleanup") if stage == "unregister" else 0,
        ]
    if stage != "unregister":
        m.client.close.side_effect = interrupt("cleanup")
    for close in (m.worker.close, m.store.close, m.worker.close):
        with pytest.raises(UserStoreDrainError) as caught:
            close()
        assert any(interrupt.__name__ in note for note in caught.value.__notes__)
    assert m.store._uncertain and m.store._transfer is m.transfer
    assert set(m.store._registered) == ({100} if stage == "close" else {100, 200})
    assert m.client.unregister_buffer.call_count == (0 if stage == "dma" else 2)
    m.client.close.assert_called_once_with()


@pytest.mark.parametrize("index", [0, 1, 2])  # type: ignore[misc]
def test_unregister_interrupt_still_drains_other_regions(
    mooncake_client: SimpleNamespace, index: int
) -> None:
    m = mooncake_client
    addresses = [100, 200, 300]
    m.transfer.device_regions.return_value = {(addr, 16) for addr in addresses}
    m.worker.register_kv_caches({})
    results: list[int | BaseException] = [0, 0, 0]
    results[index] = KeyboardInterrupt()
    m.client.unregister_buffer.side_effect = results
    with pytest.raises(UserStoreDrainError, match="unregistration"):
        m.worker.close()
    assert [c.args[0] for c in m.client.unregister_buffer.call_args_list] == addresses
    assert list(m.store._registered) == [addresses[index]]
    assert m.store._transfer is m.transfer and m.store._uncertain
    m.client.close.assert_called_once_with()


@pytest.mark.parametrize("stage", ["remove", "close"])  # type: ignore[misc]
def test_safe_cleanup_propagates_interrupt_once(ready: SimpleNamespace, stage: str) -> None:
    m = ready
    getattr(m.client, stage).side_effect = KeyboardInterrupt("interrupted cleanup")
    with pytest.raises(KeyboardInterrupt, match="interrupted cleanup"):
        m.worker.close()
    for close in (m.worker.close, m.store.close):
        with pytest.raises(SnapshotStoreError, match="interrupted cleanup"):
            close()
    assert not m.store._registered and m.store._transfer is None
    assert m.client.unregister_buffer.call_count == 2
    m.client.close.assert_called_once_with()


def test_worker_close_can_retry_before_store_takes_ownership(ready: SimpleNamespace) -> None:
    m = ready
    with patch.object(m.store, "close", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            m.worker.close()
    assert not m.worker._closed and not m.store.closed
    assert not m.worker.restore_snapshot(m.read).success
    m.get.assert_not_called()
    m.worker.close()
    assert m.client.unregister_buffer.call_count == 2
    m.client.close.assert_called_once_with()


def test_interrupted_store_lock_wait_finishes_teardown(ready: SimpleNamespace) -> None:
    m = ready
    m.statuses.update(dict.fromkeys(m.keys, -706))
    assert not m.worker.discard("g")
    blocked, release, interrupted = Event(), Event(), Event()
    retry = m.store._retry_thread
    assert retry is not None

    def remove(key: str, force: bool) -> int:
        blocked.set()
        assert release.wait(timeout=5)
        assert not m.client.close.called
        return 0

    m.client.remove.side_effect = remove
    condition = m.store._retry_condition
    with condition:
        m.clock[0] += 60
        condition.notify_all()
    assert blocked.wait(timeout=2) and not m.worker._active
    enter = type(condition).__enter__

    def interrupt_once(lock: Any) -> Any:
        if lock is condition and not interrupted.is_set():
            interrupted.set()
            raise KeyboardInterrupt("waiting for Store lock")
        return enter(lock)

    with ThreadPoolExecutor(2) as pool, patch.object(type(condition), "__enter__", interrupt_once):
        first = pool.submit(m.worker.close)
        try:
            assert interrupted.wait(timeout=2)
            other = pool.submit(m.worker.close)
            assert not m.worker.restore_snapshot(m.read).success
            assert not m.client.close.called
        finally:
            release.set()
        with pytest.raises(KeyboardInterrupt, match="Store lock"):
            first.result(timeout=3)
        with pytest.raises(SnapshotStoreError, match="Store lock"):
            other.result(timeout=3)
    retry.join(timeout=2)
    assert not retry.is_alive() and m.worker._closed and m.store.closed
    assert m.client.unregister_buffer.call_count == 2
    m.client.close.assert_called_once_with()


@pytest.mark.parametrize("lease", ["near", "long", "boundary"])  # type: ignore[misc]
def test_mooncake_close_drains_lease_or_reports_residual(
    ready: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, lease: str
) -> None:
    m = ready
    m.objects.add("peer-v2")
    if lease == "boundary":
        m.store._lease_retry_ms = 1000 + mooncake_store._LEASE_RETRY_MARGIN_MS
    m.statuses.update(dict.fromkeys(m.keys, -706))
    assert not m.store.discard("g")
    thread = m.store._retry_thread

    def expire(delay: float) -> None:
        assert 0 < delay <= 1 and not m.client.close.called
        m.clock[0] += delay
        if lease != "long":
            m.statuses.clear()

    monkeypatch.setattr(mooncake_store, "sleep", expire)
    if lease != "long":
        if lease == "near":
            m.clock[0] = 110.9
        m.store.close()
        assert m.calls == m.keys * 2 and m.objects == {"peer-v2"}
    else:
        with pytest.raises(SnapshotStoreError, match="cleanup incomplete.*-706"):
            m.store.close()
        assert m.calls == m.keys * 2 and m.objects == set(m.keys) | {"peer-v2"}
    assert not thread.is_alive()
    m.worker.close()


@pytest.mark.parametrize("after", [False, True])  # type: ignore[misc]
def test_mooncake_write_fence_failure(ready: SimpleNamespace, after: bool) -> None:
    m = ready
    error = UserStoreDrainError("device lost")
    m.transfer.drain.side_effect = [None, error] if after else [error]
    with pytest.raises(UserStoreDrainError, match="device lost"):
        m.worker.stage_snapshot(replace(m.plan, generation="other"))
    assert m.put.call_count == (2 if after else 1)
    assert "other" not in m.store._readable_sizes
    with pytest.raises(UserStoreDrainError):
        m.worker.close()
    m.client.unregister_buffer.assert_not_called()


def test_unregister_failure_keeps_failed_region_and_closes_once(ready: SimpleNamespace) -> None:
    m = ready
    m.client.unregister_buffer.side_effect = [-1, 0]
    with pytest.raises(UserStoreDrainError, match="unregistration"):
        m.worker.close()
    assert list(m.store._registered) == [100] and not m.objects


def test_close_waits_for_inflight_read(ready: SimpleNamespace) -> None:
    m = ready
    reading, release, closing = Event(), Event(), Event()

    def read(*args: object) -> list[int]:
        reading.set()
        assert release.wait(timeout=3)
        return [4, 4]

    def close() -> None:
        closing.set()
        m.worker.close()

    m.get.side_effect = read
    with ThreadPoolExecutor(2) as pool:
        pending = pool.submit(m.worker.restore_snapshot, m.read)
        try:
            assert reading.wait(timeout=2)
            closed = pool.submit(close)
            assert closing.wait(timeout=2)
            assert not closed.done() and not m.client.unregister_buffer.called
        finally:
            release.set()
        assert pending.result(timeout=2).success
        closed.result(timeout=2)
    assert not m.store._registered


@pytest.mark.parametrize("owner", ["worker", "store"])  # type: ignore[misc]
@pytest.mark.parametrize("unregister_status", [0, -1])  # type: ignore[misc]
def test_concurrent_close_shares_unregistration_result(
    ready: SimpleNamespace, owner: str, unregister_status: int
) -> None:
    m = ready
    closing = m.worker if owner == "worker" else m.store
    entered, release, second_entered = Event(), Event(), Event()

    def unregister(address: int) -> int:
        if address == 100:
            entered.set()
            assert release.wait(timeout=5)
            return unregister_status
        return 0

    def close_again() -> None:
        second_entered.set()
        closing.close()

    m.client.unregister_buffer.side_effect = unregister
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(closing.close)
        try:
            assert entered.wait(timeout=3)
            second = pool.submit(close_again)
            assert second_entered.wait(timeout=3)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.1)
            m.client.close.assert_not_called()
            assert list(m.store._registered) == [100, 200]
        finally:
            release.set()
        for close in (first, second):
            if unregister_status:
                with pytest.raises(UserStoreDrainError, match="unregistration"):
                    close.result(timeout=3)
            else:
                close.result(timeout=3)
    assert list(m.store._registered) == ([100] if unregister_status else [])
    assert m.store._transfer is (m.transfer if unregister_status else None)
    assert m.client.unregister_buffer.call_count == 2
    m.client.close.assert_called_once()


def test_mooncake_close_reports_delete_and_sdk_failure(ready: SimpleNamespace) -> None:
    m = ready
    key = m.keys[0]
    m.statuses[key] = -901
    m.client.close.return_value = -1
    with pytest.raises(SnapshotStoreError, match=f"{key}.*-901.*SDK close also failed"):
        m.worker.close()
    assert m.objects == {key}
    with pytest.raises(SnapshotStoreError, match="SDK close also failed"):
        m.worker.close()


def test_mooncake_discard_reports_timer_start_failure(
    ready: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = ready
    m.statuses[m.keys[0]] = -706
    monkeypatch.setattr(Thread, "start", Mock(side_effect=RuntimeError("start")))
    with pytest.raises(SnapshotStoreError, match="Could not schedule Mooncake discard"):
        m.store.discard("g")
    assert m.store._retry_thread is None


@pytest.mark.parametrize(  # type: ignore[misc]
    "outcome", ["absent", "first", "second", "short-rpc", "timeout", "lost", "replaced"]
)
def test_mooncake_e2e_generation_cleanup(outcome: str, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    gone_at = {"absent": 0, "first": 11.1, "second": 22.3, "short-rpc": 3.0}
    lease = 100 if outcome == "short-rpc" else 11_000
    monkeypatch.setattr(onerec_npu, "monotonic", lambda: now[0], raising=False)

    def advance(delay: float) -> None:
        assert 0 < delay <= 1
        now[0] += delay

    def generations() -> set[str]:
        result = {"older", "v2"}
        if now[0] > 0 and outcome in ("lost", "replaced"):
            result.remove("v2")
            if outcome == "replaced":
                result.add("v3")
        if now[0] < gone_at.get(outcome, 100):
            result.add("v1")
        return result

    monkeypatch.setattr(onerec_npu, "sleep", advance)

    def check() -> None:
        onerec_npu.assert_mooncake_generation_cleanup(generations, {"older"}, {"v1"}, lease)

    if outcome in gone_at:
        check()
        due = gone_at[outcome]
        assert due <= now[0] < due + 1
    else:
        with pytest.raises(AssertionError, match="retaining v2"):
            check()
        if outcome == "timeout":
            assert 22.3 < now[0] < 26
        else:
            assert now[0] <= 1


def test_cleanup_requires_every_v1_key_absent_and_v2_key_retained() -> None:
    check = onerec_npu.assert_mooncake_object_cleanup
    v1, v2 = ("a", "b"), ("c", "d")
    check(v1, (-704, -704), v2, v2)
    for statuses in ((-704, -703), (-704, 4), (-704, -901), (-704,)):
        with pytest.raises(AssertionError):
            check(v1, statuses, v2, v2)
    with pytest.raises(AssertionError, match="Incomplete retained"):
        check(v1, (-704, -704), v2, ("c",))


def test_mooncake_missing_config_names_supported_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    with pytest.raises(
        ValueError, match="^Set config_path or MOONCAKE_CONFIG_PATH for mooncake_store$"
    ):
        mooncake_store.MooncakeSnapshotStore()


@pytest.mark.parametrize("tenant", [None, "", "  ", "default", " default ", " team "])  # type: ignore[misc]
def test_mooncake_tenant_matches_native(tmp_path: Path, tenant: str | None) -> None:
    from vllm.distributed.mooncake_store import MooncakeStoreConfig

    path = tmp_path / "store.json"
    data = dict(metadata_server="m", master_server_address="s", tenant_id=tenant)
    path.write_text(json.dumps(data))
    native = MooncakeStoreConfig.from_file(str(path))
    _, kwargs, _ = mooncake_store._setup_arguments(str(path))
    assert kwargs == ({} if native.tenant_id == "default" else {"tenant_id": native.tenant_id})


@pytest.mark.parametrize(
    "extra",
    [
        {"tenant_id": 0},
        {"tenant_id": False},
        {"device_name_per_gpu": ["a"]},
        {"device_name": "a", "device_name_per_gpu": ["b"]},
    ],
)  # type: ignore[misc]
def test_mooncake_invalid_options(tmp_path: Path, extra: dict[str, object]) -> None:
    path = tmp_path / "store.json"
    path.write_text(json.dumps(dict(metadata_server="m", master_server_address="s", **extra)))
    with pytest.raises((TypeError, ValueError), match="tenant_id|device_name_per_gpu"):
        mooncake_store._setup_arguments(str(path))


@pytest.mark.parametrize(
    ("backend", "limit"), [("unknown", 1), ("mooncake_store", 0), ("mooncake_store", True)]
)  # type: ignore[misc]
def test_factory_rejects_config_before_open(backend: str, limit: int) -> None:
    config = UserStoreConfig(cast(Any, backend), limit, None, None)
    with patch.object(mooncake_store, "MooncakeSnapshotStore") as factory:
        with pytest.raises(ValueError):
            create_user_store_worker(config, Mock())
        factory.assert_not_called()


def test_factory_closes_store_on_worker_failure() -> None:
    config = UserStoreConfig("mooncake_store", 1, None, None, trust_mooncake_store=True)
    with (
        patch.object(mooncake_store, "MooncakeSnapshotStore") as factory,
        patch.object(worker_module, "UserStoreWorker", side_effect=RuntimeError("assembly failed")),
        pytest.raises(RuntimeError, match="assembly failed"),
    ):
        create_user_store_worker(config, Mock())
    factory.return_value.close.assert_called_once_with()


def _disk_replica(tier: str, length: int) -> SimpleNamespace:
    return SimpleNamespace(
        is_memory_replica=lambda: False,
        is_disk_replica=lambda: tier == "DISK",
        is_local_disk_replica=lambda: tier == "LOCAL_DISK",
        get_disk_descriptor=lambda: SimpleNamespace(object_size=length),
    )


@pytest.mark.parametrize("tier", ["DISK", "LOCAL_DISK"])  # type: ignore[misc]
def test_disk_only_restore_stops_before_get(ready: SimpleNamespace, tier: str) -> None:
    m = ready
    assert m.worker.restore_snapshot(m.read).success
    m.client.batch_get_replica_desc.reset_mock()
    m.get.reset_mock()
    m.transfer.drain.reset_mock()
    m.client.batch_get_replica_desc.return_value[m.keys[0]] = [_disk_replica(tier, 4)]
    receipt = m.worker.restore_snapshot(m.read)
    assert not receipt.success and receipt.load_failure is None
    m.client.batch_get_replica_desc.assert_called_once_with(m.keys)
    m.client.get_size.assert_not_called()
    m.get.assert_not_called()
    m.transfer.drain.assert_not_called()
    assert not m.store._uncertain
    assert "g" in m.store._readable_sizes


@pytest.mark.parametrize("tier", ["DISK", "LOCAL_DISK"])  # type: ignore[misc]
@pytest.mark.parametrize("reverse", [False, True])  # type: ignore[misc]
def test_complete_memory_replica_with_disk(
    ready: SimpleNamespace, tier: str, reverse: bool
) -> None:
    m = ready
    replicas = [_memory_replica(4), _disk_replica(tier, 3)]
    m.client.batch_get_replica_desc.return_value[m.keys[0]] = (
        replicas[::-1] if reverse else replicas
    )
    assert m.worker.restore_snapshot(m.read).success
    m.client.batch_get_replica_desc.assert_called_once_with(m.keys)
    m.client.get_size.assert_not_called()
    m.get.assert_called_once()


@pytest.mark.parametrize("tier", ["DISK", "LOCAL_DISK"])  # type: ignore[misc]
def test_matching_disk_cannot_admit_bad_memory_length(ready: SimpleNamespace, tier: str) -> None:
    m = ready
    m.client.batch_get_replica_desc.return_value[m.keys[0]] = [
        _memory_replica(3),
        _disk_replica(tier, 4),
    ]
    receipt = m.worker.restore_snapshot(m.read)
    assert not receipt.success and receipt.load_failure == "corrupt"
    m.client.get_size.assert_not_called()
    m.get.assert_not_called()


def test_unclassified_tier_keeps_mixed_metadata_inconclusive(ready: SimpleNamespace) -> None:
    m = ready
    unknown = SimpleNamespace(
        is_memory_replica=lambda: False,
        is_disk_replica=lambda: False,
        is_local_disk_replica=lambda: False,
    )
    m.client.batch_get_replica_desc.return_value[m.keys[0]] = [_memory_replica(4), unknown]
    receipt = m.worker.restore_snapshot(m.read)
    assert not receipt.success and receipt.load_failure is None
    m.client.get_size.assert_not_called()
    m.get.assert_not_called()


@pytest.mark.parametrize("empty_read", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("missing_index", [0, 1, None])  # type: ignore[misc]
def test_unresolved_get_probe_rotates(
    ready: SimpleNamespace, empty_read: bool, missing_index: int | None
) -> None:
    m = ready
    if empty_read:
        m.get.return_value = [0, 0]
    else:
        m.client.batch_get_replica_desc.return_value = {}
    reports = dict.fromkeys(m.keys, -703)
    if missing_index is not None:
        reports[m.keys[missing_index]] = -704
    m.client.get_size.side_effect = reports.__getitem__

    for index in range(1 if missing_index == 0 else 2):
        receipt = m.worker.restore_snapshot(m.read)
        assert not receipt.success
        assert receipt.load_failure == ("missing" if index == missing_index else None)
        assert m.client.get_size.call_count == index + 1
        assert m.client.get_size.call_args.args == (m.keys[index],)
    assert m.get.call_count == (m.client.get_size.call_count if empty_read else 0)
    assert not m.store._uncertain


def test_discard_owns_pending_retries_before_deadline(ready: SimpleNamespace) -> None:
    m = ready
    m.statuses.update(dict.fromkeys(m.keys, -901))
    errors = []
    for _ in range(3):
        try:
            assert not m.store.discard("g")
        except SnapshotStoreError as error:
            errors.append(error)
    assert m.calls == m.keys
    assert not errors
    assert all(retry.retries == 0 for retry in m.store._deferred.values())
    thread = m.store._retry_thread
    assert thread is not None
    m.statuses.clear()
    m.advance(102)
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert m.calls == m.keys + m.keys
    assert not m.objects and not m.store._deferred


def test_mooncake_initial_fence_latches_quarantine_before_releasing_store(
    ready: SimpleNamespace,
) -> None:
    m = ready
    m.transfer.drain.side_effect = [UserStoreDrainError("initial drain"), None, None]
    with pytest.raises(UserStoreDrainError, match="initial drain"):
        m.store.transfer_pages("g", (2, 4), (4, 4), write=False)
    try:
        with pytest.raises(UserStoreDrainError, match="quarantined"):
            m.store.transfer_pages("next", (2, 4), (4, 4), write=True)
        m.get.assert_not_called()
        m.put.assert_called_once()
    finally:
        if m.store._uncertain:
            with pytest.raises(UserStoreDrainError):
                m.store.close()
        else:
            m.store.close()


def test_sdk_close_reports_same_error_to_all_callers(ready: SimpleNamespace) -> None:
    m = ready
    assert m.store.discard("g")
    m.client.close.side_effect = TimeoutError("SDK close timed out")
    seen = []
    for close in (m.worker.close, m.worker.close, m.store.close):
        with pytest.raises((SnapshotStoreError, TimeoutError)) as caught:
            close()
        seen.append(caught.value)
    assert all(type(error) is SnapshotStoreError for error in seen)
    assert len({str(error) for error in seen}) == 1
    assert isinstance(seen[0].__cause__, TimeoutError)
    m.client.close.assert_called_once()


@pytest.mark.parametrize(
    "opts",
    [
        {},
        {"trust_mooncake_store": False},
        {"trust_mooncake_store": "true"},
        {"trust_mooncake_store": 1},
        {"trust_mooncake_store": None},
    ],
)  # type: ignore[misc]
def test_mooncake_requires_explicit_trust(opts: dict[str, object]) -> None:
    with (
        patch.object(mooncake_store, "MooncakeSnapshotStore") as factory,
        pytest.raises(ValueError, match="trust_mooncake_store"),
    ):
        _worker(Mock(), store_backend="mooncake_store", **opts)
    factory.assert_not_called()


def test_mooncake_accepts_explicit_trust() -> None:
    with patch.object(mooncake_store, "MooncakeSnapshotStore") as factory:
        _worker(Mock(), store_backend="mooncake_store", trust_mooncake_store=True)
    factory.assert_called_once_with(None)


def test_mooncake_factory_refuses_untrusted_config() -> None:
    config = UserStoreConfig("mooncake_store", 1, None, None)
    with (
        patch.object(mooncake_store, "MooncakeSnapshotStore") as factory,
        pytest.raises(ValueError, match="trust_mooncake_store"),
    ):
        create_user_store_worker(config, Mock())
    factory.assert_not_called()


def test_local_host_rejects_mooncake_trust_option() -> None:
    with pytest.raises(
        ValueError, match="Unknown UserStoreConnector options.*trust_mooncake_store"
    ):
        _worker(Mock(), store_backend="local_host", trust_mooncake_store=True)


@pytest.mark.parametrize("reply", [[-900, -900], [-901, -901], [0, -901]])  # type: ignore[misc]
@pytest.mark.parametrize("defer", [False, True])  # type: ignore[misc]
def test_put_master_rpc_failure_cleans_only_the_failed_generation(
    ready: SimpleNamespace, reply: list[int], defer: bool
) -> None:
    m = ready
    failed_keys = [mooncake_store._object_key("rpc-failed", index) for index in range(2)]

    def fail_after_publishing(keys: list[str], *_: object) -> list[int]:
        assert keys == failed_keys
        # A lost finalization reply may leave one of the targets readable remotely.
        m.objects.add(keys[0])
        return reply

    m.put.side_effect = fail_after_publishing
    if defer:
        m.statuses[failed_keys[0]] = -901
    m.transfer.drain.reset_mock()
    receipt = m.worker.stage_snapshot(replace(m.plan, generation="rpc-failed"))
    assert not receipt.success and receipt.manifest is None
    assert receipt.error and str(reply) in receipt.error
    assert m.transfer.drain.call_count == 2
    assert m.calls == failed_keys
    assert "rpc-failed" not in m.store._readable_sizes
    assert not m.store._uncertain
    assert m.worker.restore_snapshot(m.read).success
    m.get.assert_called_once_with(m.keys, [[104, 108], [204, 208]], [[2, 2], [2, 2]])

    if defer:
        assert set(m.store._deferred) == {("rpc-failed", failed_keys[0])}
        thread = m.store._retry_thread
        assert thread is not None
        m.statuses.clear()
        m.advance(102)
        thread.join(timeout=2)
        assert not thread.is_alive()
    assert m.objects == set(m.keys) and not m.store._deferred
    m.worker.close()
    m.client.close.assert_called_once_with()
    assert not m.store._registered


@pytest.mark.parametrize("failure", [None, "dma", "unregister", "sdk"])  # type: ignore[misc]
def test_close_unregisters_after_join_interrupt(
    ready: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    m = ready
    m.statuses.update(dict.fromkeys(m.keys, -706))
    assert not m.worker.discard("g")
    worker = m.store._retry_thread
    assert worker is not None
    join = worker.join
    events: list[str] = []

    def interrupt() -> None:
        join(timeout=2)
        assert not worker.is_alive()
        events.append("joined")
        raise KeyboardInterrupt("join interrupted")

    def unregister(address: int) -> int:
        events.append(f"unregister:{address}")
        return -1 if failure == "unregister" and address == 100 else 0

    def close() -> int:
        events.append("close")
        return -1 if failure in ("unregister", "sdk") else 0

    monkeypatch.setattr(worker, "join", interrupt)
    monkeypatch.setattr(mooncake_store, "sleep", lambda _: None)
    m.client.unregister_buffer.side_effect = unregister
    m.client.close.side_effect = close
    if failure == "dma":
        m.store.quarantine(CloseOutcome())
    if failure in ("dma", "unregister"):
        with pytest.raises(UserStoreDrainError) as drain:
            m.worker.close()
        assert m.store._transfer is m.transfer and m.store._registered
        if failure == "unregister":
            assert set(m.store._registered) == {100}
            assert any("SDK close" in note for note in drain.value.__notes__)
        with pytest.raises(UserStoreDrainError):
            m.worker.close()
    else:
        with pytest.raises(KeyboardInterrupt, match="join interrupted") as caught:
            m.worker.close()
        if failure == "sdk":
            assert any("SDK close" in note for note in caught.value.__notes__)
        assert not m.store._registered and m.store._transfer is None
        with pytest.raises(SnapshotStoreError, match="join interrupted"):
            m.worker.close()
    expected = [] if failure == "dma" else ["unregister:100", "unregister:200"]
    assert events == ["joined", *expected, "close"]
    m.client.close.assert_called_once_with()


@pytest.mark.parametrize("confirm_exit", [False, True])  # type: ignore[misc]
def test_interrupted_join_requires_retry_loop_exit(
    ready: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, confirm_exit: bool
) -> None:
    m = ready
    release = Event()
    retry = m.store._retry_discards

    def parked() -> None:
        assert release.wait(timeout=5)
        retry()

    monkeypatch.setattr(m.store, "_retry_discards", parked)
    m.statuses.update(dict.fromkeys(m.keys, -706))
    assert not m.worker.discard("g")
    worker = m.store._retry_thread
    join = worker.join

    def interrupt() -> None:
        if confirm_exit:
            release.set()
        raise KeyboardInterrupt("interrupted while joining")

    monkeypatch.setattr(worker, "join", interrupt)
    monkeypatch.setattr(worker, "is_alive", lambda: False)
    monkeypatch.setattr(mooncake_store, "sleep", lambda _: None)
    try:
        if confirm_exit:
            with pytest.raises(KeyboardInterrupt, match="interrupted while joining"):
                m.worker.close()
            assert m.store._retry_thread is None and not m.store._registered
        else:
            monkeypatch.setattr(mooncake_store, "_CLOSE_LEASE_WAIT_S", 0)
            with pytest.raises(UserStoreDrainError, match="exit unconfirmed"):
                m.worker.close()
            m.client.unregister_buffer.assert_not_called()
            assert m.store._uncertain and m.store._transfer is m.transfer
    finally:
        release.set()
        join(timeout=2)
    m.client.close.assert_called_once_with()


@pytest.mark.parametrize("unregistration_fails", [False, True])  # type: ignore[misc]
def test_close_unregisters_after_lease_wait_interrupt(
    ready: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, unregistration_fails: bool
) -> None:
    m = ready
    m.statuses.update(dict.fromkeys(m.keys, -706))
    events: list[str] = []

    def interrupt(_: float) -> None:
        events.append("wait")
        raise KeyboardInterrupt("lease wait interrupted")

    def unregister(address: int) -> int:
        events.append(f"unregister:{address}")
        return -1 if address == 100 and unregistration_fails else 0

    def close() -> int:
        events.append("close")
        return -1 if unregistration_fails else 0

    monkeypatch.setattr(mooncake_store, "sleep", interrupt)
    m.client.unregister_buffer.side_effect = unregister
    m.client.close.side_effect = close
    with pytest.raises((KeyboardInterrupt, SnapshotStoreError, UserStoreDrainError)) as caught:
        m.worker.close()

    assert events == ["wait", "unregister:100", "unregister:200", "close"]
    m.client.close.assert_called_once_with()
    if unregistration_fails:
        assert isinstance(caught.value, UserStoreDrainError)
        assert any("SDK close also failed" in note for note in caught.value.__notes__)
        assert set(m.store._registered) == {100} and m.store._uncertain
        assert m.store._transfer is m.transfer
    else:
        assert isinstance(caught.value, KeyboardInterrupt)
        assert str(caught.value) == "lease wait interrupted"
        assert not m.store._registered and m.store._transfer is None
