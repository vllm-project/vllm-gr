# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import json
import sys
from dataclasses import replace
from hashlib import sha256
from threading import Event
from types import ModuleType
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from tests.helpers import onerec_npu
from vllm_gr.v1.distributed.kv_transfer.user_store.backends import mooncake_store
from vllm_gr.v1.distributed.kv_transfer.user_store.backends.local_host import (
    LocalHostSnapshotStore,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.backends.mooncake_store import (
    MooncakeSnapshotStore,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
    SnapshotKey,
    SnapshotManifest,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.setup import (
    create_user_store_worker,
    read_user_store_config,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.store import (
    SnapshotCatalog,
    SnapshotPayloadError,
    SnapshotStoreError,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _manifest(generation: str) -> SnapshotManifest:
    digest = sha256(b"history").hexdigest()
    return SnapshotManifest(
        key=SnapshotKey("test", None, "user", "v1", 4, digest),
        generation=generation,
        num_tokens=4,
        block_size=2,
        layout_id="layout",
        sizes=(7,),
        digests=(digest,),
    )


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
    store = LocalHostSnapshotStore(4)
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


class _FakeMooncakeClient:
    def __init__(self) -> None:
        self.setup_args: tuple[object, ...] = ()
        self.objects: dict[str, bytes] = {}
        self.get_calls: list[str] = []
        self.remove_statuses: dict[str, int] = {}
        self.remove_calls: list[str] = []
        self.remove_attempted = Event()
        self.closed = False

    def setup(self, *args: object, **kwargs: object) -> int:
        self.setup_args = args
        return 0

    def put(self, key: str, payload: bytes) -> int:
        self.objects[key] = payload
        return 0

    def get(self, key: str) -> bytes:
        self.get_calls.append(key)
        return self.objects.get(key, b"")

    def remove(self, key: str, force: bool) -> int:
        assert not force and not self.closed
        self.remove_calls.append(key)
        status = self.remove_statuses.get(key)
        if status is None:
            status = 0 if self.objects.pop(key, None) is not None else -704
        self.remove_attempted.set()
        return status

    def close(self) -> int:
        assert not self.closed
        self.closed = True
        return 0


@pytest.fixture  # type: ignore[misc]
def mooncake_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[_FakeMooncakeClient, Path]:
    client = _FakeMooncakeClient()
    sdk = ModuleType("mooncake.store")
    sdk.MooncakeDistributedStore = lambda: client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", ModuleType("mooncake"))
    monkeypatch.setitem(sys.modules, "mooncake.store", sdk)
    config = tmp_path / "store.json"
    config.write_text(
        json.dumps(
            {
                "local_hostname": "127.0.0.1",
                "metadata_server": "P2PHANDSHAKE",
                "master_server_address": "127.0.0.1:50051",
                "global_segment_size": "2MB",
                "local_buffer_size": "1MB",
                "protocol": "tcp",
                "kv_lease_ttl_ms": 11000,
            }
        ),
        encoding="utf-8",
    )
    return client, config


@pytest.mark.parametrize("backend", ["local_host", "mooncake_store"])  # type: ignore[misc]
def test_store_reads_whole_generations(
    backend: str, mooncake_client: tuple[_FakeMooncakeClient, Path]
) -> None:
    client, config = mooncake_client
    store = (
        LocalHostSnapshotStore(1024)
        if backend == "local_host"
        else MooncakeSnapshotStore(str(config))
    )
    try:
        store.batch_put("ready", (b"a", b"bc"))
        assert store.batch_get("ready", (1, 2)) == (b"a", b"bc")
        calls = client.get_calls.copy()
        for invalid in ((1,), (1, 2, 3), (2, 1), (1, 3), (True, 2)):
            with pytest.raises(SnapshotStoreError) as error:
                store.batch_get("ready", invalid)
            assert not isinstance(error.value, SnapshotPayloadError)
        assert client.get_calls == calls
        assert store.discard("ready")
        with pytest.raises(SnapshotStoreError):
            store.batch_get("ready", (1, 2))
        assert client.get_calls == calls
    finally:
        store.close()
    with pytest.raises(SnapshotStoreError, match="closed"):
        store.batch_put("ready", (b"a", b"bc"))
    with pytest.raises(SnapshotStoreError, match="closed"):
        store.batch_get("ready", (1, 2))
    with pytest.raises(SnapshotStoreError, match="closed"):
        store.discard("ready")
    assert client.get_calls == calls
    store.close()


@pytest.mark.parametrize("backend", ["local_host", "mooncake_store"])  # type: ignore[misc]
def test_worker_setup_selects_store_and_payload_limit(
    backend: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = backend == "local_host"
    client = None
    options: dict[str, object]
    if local:
        monkeypatch.setitem(sys.modules, "mooncake.store", None)
        options = {"capacity_bytes": 1024}
    else:
        client, path = request.getfixturevalue("mooncake_client")
        options = {"config_path": str(path)}
    transfer_config = Mock(
        kv_connector="UserStoreConnector",
        kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={"store_backend": backend, "max_snapshot_bytes": 2048, **options},
    )
    config = read_user_store_config(transfer_config)
    assert config is not None
    adapter = Mock()
    monkeypatch.setitem(sys.modules, "vllm_gr.v1.worker.npu.user_store_transfer", None)
    worker = create_user_store_worker(config, adapter)
    try:
        assert worker.transfer is adapter
        assert isinstance(worker.store, LocalHostSnapshotStore if local else MooncakeSnapshotStore)
        assert worker.max_snapshot_bytes == (1024 if local else 2048)
    finally:
        worker.close()
    if client is not None:
        assert client.closed


def test_mooncake_short_payload_is_corrupt(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
) -> None:
    client, config = mooncake_client
    store = MooncakeSnapshotStore(str(config))
    try:
        assert client.setup_args[2:4] == (2 * 1024**2, 1024**2)
        store.batch_put("ready", (b"abc", b"def"))
        client.objects[mooncake_store._object_key("ready", 1)] = b"d"
        with pytest.raises(SnapshotPayloadError, match="wrong size") as error:
            store.batch_get("ready", (3, 3))
        assert error.value.reason == "corrupt"
    finally:
        store.close()


@pytest.mark.parametrize(
    ("failure_index", "committed", "retained"),
    [(0, False, False), (1, False, False), (1, True, False), (1, True, True)],
)  # type: ignore[misc]
def test_mooncake_rolls_back_only_attempted_keys(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
    monkeypatch: pytest.MonkeyPatch,
    failure_index: int,
    committed: bool,
    retained: bool,
) -> None:
    client, config = mooncake_client
    store = MooncakeSnapshotStore(str(config))
    try:
        store.batch_put("ready", (b"keep",))
        previous = client.objects.copy()
        put = client.put
        keys = [mooncake_store._object_key("partial", i) for i in range(3)]
        current_key = keys[failure_index]
        if retained:
            client.remove_statuses[current_key] = -901

        def fail(key: str, payload: bytes) -> int:
            if key == current_key:
                if committed:
                    put(key, payload)
                    raise TimeoutError("put reply lost")
                return -1
            return put(key, payload)

        monkeypatch.setattr(client, "put", fail)
        with pytest.raises((SnapshotStoreError, TimeoutError)):
            store.batch_put("partial", (b"a", b"bb", b"ccc"))
        assert client.remove_calls == keys[: failure_index + 1]
        if retained:
            assert store._objects["partial"] == {current_key: -901}
            assert client.objects == {**previous, current_key: b"bb"}
        with pytest.raises(SnapshotStoreError) as error:
            store.batch_get("partial", (1, 2, 3))
        assert not isinstance(error.value, SnapshotPayloadError)
        assert not client.get_calls
        if retained:
            del client.remove_statuses[current_key]
            assert store.discard("partial")
        assert client.objects == previous
        assert store.batch_get("ready", (4,)) == (b"keep",)
    finally:
        store.close()


@pytest.mark.parametrize(
    ("probe_result", "reason"),
    [(0, "missing"), (1, None), (-1, None), (False, None), (None, None), (TimeoutError(), None)],
)  # type: ignore[misc]
def test_mooncake_empty_read_requires_authoritative_absence(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
    monkeypatch: pytest.MonkeyPatch,
    probe_result: object,
    reason: str | None,
) -> None:
    client, config = mooncake_client
    store = MooncakeSnapshotStore(str(config))
    store.batch_put("ready", (b"abc",))
    (key,) = client.objects
    probe = None
    if probe_result is not None:
        probe = Mock(return_value=probe_result)
        if isinstance(probe_result, Exception):
            probe.side_effect = probe_result
        monkeypatch.setattr(client, "is_exist", probe, raising=False)
    assert store.batch_get("ready", (3,)) == (b"abc",)
    if probe is not None:
        probe.assert_not_called()
    payload = client.objects.pop(key)
    with pytest.raises(SnapshotStoreError) as error:
        store.batch_get("ready", (3,))
    if probe is not None:
        probe.assert_called_once_with(key)
    if reason is None:
        assert not isinstance(error.value, SnapshotPayloadError)
        client.objects[key] = payload
        assert store.batch_get("ready", (3,)) == (payload,)
    else:
        assert isinstance(error.value, SnapshotPayloadError) and error.value.reason == reason
    store.close()


def test_mooncake_discard_waits_for_lease_without_another_step(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, config = mooncake_client
    now = [100.0]
    monkeypatch.setattr(mooncake_store, "monotonic", lambda: now[0])
    caplog.set_level("INFO", logger=mooncake_store.logger.name)

    store = MooncakeSnapshotStore(str(config))
    try:
        store.batch_put("lease", (b"abc", b"def"))
        leased_key, other_key = client.objects
        client.remove_statuses[leased_key] = -706
        assert not store.discard("lease")
        assert client.remove_calls == [leased_key, other_key]
        assert client.objects == {leased_key: b"abc"}
        assert "status=-706 retry_in_ms=11100" in caplog.text
        with pytest.raises(SnapshotStoreError) as error:
            store.batch_get("lease", (3, 3))
        assert not isinstance(error.value, SnapshotPayloadError)
        assert not client.get_calls

        now[0] = 111.0
        assert not store.discard("lease")
        assert client.remove_calls == [leased_key, other_key]
        with store._retry_condition:
            now[0] = 111.2
            del client.remove_statuses[leased_key]
            client.remove_attempted.clear()
            store._retry_condition.notify()
        assert client.remove_attempted.wait(timeout=2)
        with store._lock:
            assert not client.objects
            assert "lease" not in store._objects
        assert client.remove_calls == [leased_key, other_key, leased_key]
        assert "discard completed generation=lease" in caplog.text
    finally:
        store.close()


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


def test_mooncake_discard_reports_error_code_and_accepts_missing_object(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
) -> None:
    client, config = mooncake_client
    store = MooncakeSnapshotStore(str(config))
    try:
        store.batch_put("rpc", (b"abc",))
        (key,) = client.objects
        client.remove_statuses[key] = -901
        with pytest.raises(SnapshotStoreError, match="-901"):
            store.discard("rpc")
        assert store._objects["rpc"] == {key: -901}
        with pytest.raises(SnapshotStoreError):
            store.batch_get("rpc", (3,))
        assert not client.get_calls
        del client.remove_statuses[key]
        del client.objects[key]
        assert store.discard("rpc")
        assert not store._objects
        assert store._retry_thread is None
    finally:
        store.close()


def test_mooncake_discards_mixed_failures_per_key(
    mooncake_client: tuple[_FakeMooncakeClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, config = mooncake_client
    now = [100.0]
    monkeypatch.setattr(mooncake_store, "monotonic", lambda: now[0])
    store = MooncakeSnapshotStore(str(config))
    try:
        store.batch_put("mixed", (b"a", b"b", b"c", b"d"))
        leased, failed, removed, missing = client.objects
        del client.objects[missing]
        client.remove_statuses.update({leased: -706, failed: -901})
        with pytest.raises(SnapshotStoreError, match="-901"):
            store.discard("mixed")
        assert client.remove_calls == [leased, failed, removed, missing]
        with pytest.raises(SnapshotStoreError, match="-901"):
            store.discard("mixed")
        assert client.remove_calls == [leased, failed, removed, missing, failed]
        with store._retry_condition:
            now[0] = 111.2
            del client.remove_statuses[leased]
            client.remove_attempted.clear()
            store._retry_condition.notify()
        assert client.remove_attempted.wait(timeout=2)
        with store._lock:
            assert client.objects == {failed: b"b"}
            assert client.remove_calls == [leased, failed, removed, missing, failed, leased]
        del client.remove_statuses[failed]
        assert store.discard("mixed")
        assert client.remove_calls[-1] == failed
        assert not client.objects
    finally:
        client.remove_statuses.clear()
        now[0] += 12
        store.close()


@pytest.mark.parametrize("last_status", [-706, -901])  # type: ignore[misc]
def test_mooncake_discard_stops_after_two_delayed_attempts(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    last_status: int,
) -> None:
    client, config = mooncake_client
    now = [100.0]
    monkeypatch.setattr(mooncake_store, "monotonic", lambda: now[0])
    store = MooncakeSnapshotStore(str(config))
    try:
        store.batch_put("renewed-lease", (b"abc",))
        (key,) = client.objects
        client.remove_statuses[key] = -706
        assert not store.discard("renewed-lease")
        worker = store._retry_thread
        assert worker is not None

        for step, status in ((111.2, -706), (122.4, last_status)):
            with store._retry_condition:
                now[0] = step
                client.remove_statuses[key] = status
                client.remove_attempted.clear()
                store._retry_condition.notify()
            assert client.remove_attempted.wait(timeout=2)
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert client.remove_calls == [key] * 3
        assert "delayed discard failed" in caplog.text
        assert str(last_status) in caplog.text
        assert store._objects["renewed-lease"] == {key: last_status}
        if last_status == -706:
            with pytest.raises(SnapshotStoreError, match="-706"):
                store.discard("renewed-lease")
            assert store._retry_thread is None
            assert client.remove_calls == [key] * 3
        now[0] = 133.6
        del client.remove_statuses[key]
    finally:
        store.close()


@pytest.mark.parametrize("near_deadline", [True, False])  # type: ignore[misc]
def test_mooncake_close_drains_lease_or_reports_residual(
    mooncake_client: tuple[_FakeMooncakeClient, Path],
    monkeypatch: pytest.MonkeyPatch,
    near_deadline: bool,
) -> None:
    client, config = mooncake_client
    now = [100.0]
    monkeypatch.setattr(mooncake_store, "monotonic", lambda: now[0])
    store = MooncakeSnapshotStore(str(config))
    store.batch_put("lease", (b"abc",))
    (key,) = client.objects
    client.objects["peer-v2"] = b"new"
    client.remove_statuses[key] = -706
    assert not store.discard("lease")
    worker = store._retry_thread
    assert worker is not None

    def expire_lease(delay: float) -> None:
        assert near_deadline and 0 < delay <= 1.0 and not client.closed
        now[0] += delay
        del client.remove_statuses[key]

    monkeypatch.setattr(mooncake_store, "sleep", expire_lease)
    if near_deadline:
        now[0] = 110.9
        store.close()
        assert client.remove_calls == [key, key]
        assert client.objects == {"peer-v2": b"new"}
    else:
        with pytest.raises(SnapshotStoreError, match=f"cleanup incomplete.*lease.*{key}.*-706"):
            store.close()
        assert client.remove_calls == [key]
        assert client.objects == {key: b"abc", "peer-v2": b"new"}
    assert not worker.is_alive()
    assert client.closed
    store.close()


def test_mooncake_close_reports_delete_and_sdk_failure(
    mooncake_client: tuple[_FakeMooncakeClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, config = mooncake_client
    store = MooncakeSnapshotStore(str(config))
    store.batch_put("uncleared", (b"abc",))
    (key,) = client.objects
    client.remove_statuses[key] = -901
    close = client.close

    def close_with_error() -> int:
        close()
        return -1

    monkeypatch.setattr(client, "close", close_with_error)
    with pytest.raises(SnapshotStoreError, match=f"uncleared.*{key}.*-901.*SDK close also failed"):
        store.close()
    assert client.closed and client.objects == {key: b"abc"}
    store.close()


def test_mooncake_discard_reports_timer_start_failure(
    mooncake_client: tuple[_FakeMooncakeClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, config = mooncake_client
    store = MooncakeSnapshotStore(str(config))
    store.batch_put("lease", (b"abc",))
    (key,) = client.objects
    client.remove_statuses[key] = -706
    monkeypatch.setattr(mooncake_store.Thread, "start", Mock(side_effect=RuntimeError("start")))
    with pytest.raises(SnapshotStoreError, match="Could not schedule Mooncake discard"):
        store.discard("lease")
    assert store._retry_thread is None
    del client.remove_statuses[key]
    store.close()
    assert client.closed and not client.objects


def test_mooncake_missing_config_names_supported_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    with pytest.raises(
        ValueError, match="^Set config_path or MOONCAKE_CONFIG_PATH for mooncake_store$"
    ):
        MooncakeSnapshotStore()
