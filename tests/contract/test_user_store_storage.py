# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from threading import Event, Thread
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock, patch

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


def test_catalog_unknown_invalidation_does_not_allocate_fences() -> None:
    catalog = SnapshotCatalog()
    version = _manifest("first").key.version_key
    for index in range(32):
        unknown = replace(version, history_version=f"unknown-{index}")
        assert catalog.invalidate(unknown) is None
    assert not catalog._epochs


def test_catalog_invalidation_rejects_unpublished_generation() -> None:
    catalog = SnapshotCatalog()
    first = _manifest("first")
    version = first.key.version_key
    initial_epoch = catalog.epoch(version)
    assert catalog.invalidate(version, fence_pending_save=True) is None
    assert not catalog.commit(first, initial_epoch)
    assert catalog.lookup(first.key) is None

    second = replace(first, generation="second")
    assert catalog.commit(second, catalog.epoch(version))
    assert catalog.lookup(second.key) is second
    assert not catalog.commit(first, initial_epoch)
    assert catalog.invalidate(version) is second
    assert catalog.lookup(second.key) is None


def test_catalog_revokes_one_version_and_keeps_its_history_binding() -> None:
    catalog = SnapshotCatalog()
    first = _manifest("first")
    version = first.key.version_key
    second = replace(first, key=replace(first.key, history_version="v2"), generation="second")
    other_salt = replace(first, key=replace(first.key, cache_salt="other"), generation="salted")
    conflicting = replace(
        first,
        key=replace(first.key, history_digest=sha256(b"different").hexdigest()),
        generation="conflict",
    )
    for manifest in (first, second, other_salt):
        assert catalog.commit(manifest, catalog.epoch(manifest.key.version_key))
    assert conflicting.key.version_key == version
    assert not catalog.matches_history(conflicting.key)
    assert not catalog.commit(conflicting, catalog.epoch(version))
    assert catalog.lookup(conflicting.key) is None

    assert catalog.invalidate(version) is first
    assert catalog.lookup(first.key) is None
    assert catalog.lookup(second.key) is second
    assert catalog.lookup(other_salt.key) is other_salt
    assert not catalog.commit(conflicting, catalog.epoch(version))
    assert catalog.commit(replace(first, generation="refilled"), catalog.epoch(version))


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
        "setup close register_buffer unregister_buffer remove batch_is_exist "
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
    worker = _worker(transfer, store_backend="mooncake_store", config_path=str(config))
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
    assert set(m.keys) == m.objects and len(m.objects) == 2
    return m


def test_local_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mooncake.store", None)
    monkeypatch.setitem(sys.modules, "vllm_gr.platforms.npu.user_store_transfer", None)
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


def test_registration_rollback(mooncake_client: SimpleNamespace) -> None:
    m = mooncake_client
    m.client.register_buffer.side_effect = [0, -1]
    with pytest.raises(SnapshotStoreError):
        m.worker.register_kv_caches({})
    m.client.unregister_buffer.assert_called_once_with(100)
    assert not m.worker.stage_snapshot(m.plan).success
    m.put.assert_not_called()


@pytest.mark.parametrize(
    "status,reason",
    [(-704, "missing"), (1, "corrupt"), (5, "corrupt"), (-801, "corrupt"), (-702, None)],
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
    assert m.store.discard("partial") and set(m.keys) == m.objects
    assert m.worker.restore_snapshot(m.read).success


@pytest.mark.parametrize(
    "reply", [[], [0, False], [-800, 0], [-901, 0], [-9999, 0], TimeoutError()]
)  # type: ignore[misc]
@pytest.mark.parametrize("write", [True, False])  # type: ignore[misc]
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
        assert len(m.store._objects["partial"]) == 2


@pytest.mark.parametrize("probe", [0, 1, -1, False, None, TimeoutError()])  # type: ignore[misc]
def test_empty_read_needs_confirmed_absence(ready: SimpleNamespace, probe: object) -> None:
    m = ready
    m.get.return_value = [4, 0]
    exists = m.client.batch_is_exist
    exists.side_effect = probe if isinstance(probe, Exception) else None
    exists.return_value = [probe]
    receipt = m.worker.restore_snapshot(m.read)
    exists.assert_called_once_with([m.keys[1]])
    assert not receipt.success
    assert receipt.load_failure == ("missing" if type(probe) is int and probe == 0 else None)


def test_mooncake_discard_waits_for_lease_without_another_step(
    ready: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    m = ready
    caplog.set_level("INFO", logger=mooncake_store.logger.name)
    first, second = m.keys
    m.statuses[first] = -706
    assert not m.store.discard("g")
    assert m.calls == [first, second] and m.objects == {first}
    assert "status=-706 retry_in_ms=11100" in caplog.text
    assert not m.worker.restore_snapshot(m.read).success
    m.get.assert_not_called()
    m.clock[0] = 111.0
    assert not m.store.discard("g") and m.calls == m.keys
    m.statuses.clear()
    m.advance(111.2)
    assert not m.objects and not m.store._objects
    assert m.calls == [first, second, first] and "discard completed generation=g" in caplog.text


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
        with pytest.raises(SnapshotStoreError, match="-901"):
            m.store.discard("g")
    assert m.calls == [leased, failed, failed]
    del m.statuses[leased]
    m.advance(112)
    assert m.objects == {failed} and m.calls[-1] == leased
    m.statuses.clear()
    m.objects.remove(failed)
    assert m.store.discard("g") and not m.store._objects and m.calls[-1] == failed


@pytest.mark.parametrize("last_status", [-706, -901])  # type: ignore[misc]
def test_mooncake_discard_stops_after_two_delayed_attempts(
    ready: SimpleNamespace, caplog: pytest.LogCaptureFixture, last_status: int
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
    assert "delayed discard failed" in caplog.text and str(last_status) in caplog.text
    assert m.store._objects["g"] == {key: last_status}
    if last_status == -706:
        with pytest.raises(SnapshotStoreError, match="-706"):
            m.store.discard("g")
    assert m.store._retry_thread is None and len(m.calls) == 4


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
        assert lease != "long" and 0 < delay <= 1 and not m.client.close.called
        m.clock[0] += delay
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
        assert m.calls == m.keys and m.objects == set(m.keys) | {"peer-v2"}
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
    if after:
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


def test_mooncake_close_reports_delete_and_sdk_failure(ready: SimpleNamespace) -> None:
    m = ready
    key = m.keys[0]
    m.statuses[key] = -901
    m.client.close.return_value = -1
    with pytest.raises(SnapshotStoreError, match=f"{key}.*-901.*SDK close also failed"):
        m.worker.close()
    assert m.objects == {key}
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
    ("after_wait", "passes"),
    [
        (None, True),
        ({"older", "v2"}, True),
        ({"older", "v1", "v2"}, False),
        ({"older"}, False),
    ],
    ids=["already-absent", "lease-expires", "v1-remains", "v2-disappears"],
)
def test_mooncake_e2e_generation_cleanup(
    after_wait: set[str] | None, passes: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    observations = [{"older", "v2"}]
    if after_wait is not None:
        observations[0].add("v1")
        observations.append(after_wait)
    generations = iter(observations)
    sleeps: list[float] = []
    monkeypatch.setattr(onerec_npu, "sleep", sleeps.append)

    def assert_cleanup() -> None:
        onerec_npu.assert_mooncake_generation_cleanup(
            lambda: next(generations), {"older"}, {"v1"}, 100
        )

    if passes:
        assert_cleanup()
    else:
        with pytest.raises(AssertionError, match="deleting v1 while retaining v2"):
            assert_cleanup()
    assert sleeps == ([] if after_wait is None else [2.1])
    assert next(generations, None) is None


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
    config = UserStoreConfig("mooncake_store", 1, None, None)
    with (
        patch.object(mooncake_store, "MooncakeSnapshotStore") as factory,
        patch.object(worker_module, "UserStoreWorker", side_effect=RuntimeError("assembly failed")),
        pytest.raises(RuntimeError, match="assembly failed"),
    ):
        create_user_store_worker(config, Mock())
    factory.return_value.close.assert_called_once_with()
