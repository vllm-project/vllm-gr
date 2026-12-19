# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from collections.abc import Mapping
from dataclasses import replace

import pytest

from vllm_gr.v1.distributed.kv_transfer.user_store.backends.local_host import (
    LocalHostSnapshotStore,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
    SnapshotKey,
    SnapshotLoadPlan,
    SnapshotSavePlan,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.worker import (
    UserStoreDrainError,
    UserStoreWorker,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


class _Store:
    def __init__(self) -> None:
        self.payloads: dict[str, tuple[bytes, ...]] = {}
        self.reads = 0
        self.read_error: Exception | None = None

    def batch_put(self, generation: str, payloads: tuple[bytes, ...]) -> None:
        self.payloads[generation] = payloads

    def batch_get(self, generation: str, sizes: tuple[int, ...]) -> tuple[bytes, ...]:
        self.reads += 1
        if self.read_error is not None:
            raise self.read_error
        return self.payloads[generation]

    def discard(self, generation: str) -> bool:
        self.payloads.pop(generation, None)
        return True

    def close(self) -> None:
        self.payloads.clear()


class _Transfer:
    layout_id = "test-layout"

    def __init__(self) -> None:
        self.restored: dict[tuple[int, ...], tuple[bytes, ...]] = {}
        self.drain_fails = False

    def register_kv_caches(self, kv_caches: Mapping[str, object]) -> None:
        pass

    def payload_sizes(self, block_ids: tuple[int, ...], block_size: int) -> tuple[int, ...]:
        assert block_size == 1
        return (len(block_ids), len(block_ids))

    def copy_to_host(self, block_ids: tuple[int, ...]) -> tuple[bytes, ...]:
        return (b"k" * len(block_ids), b"v" * len(block_ids))

    def copy_from_host(self, block_ids: tuple[int, ...], payloads: tuple[bytes, ...]) -> None:
        if self.drain_fails:
            raise UserStoreDrainError("device lost")
        self.restored[block_ids] = payloads


def _save_plan() -> SnapshotSavePlan:
    key = SnapshotKey("scope", None, "uid", "v1", 2, "0" * 64)
    return SnapshotSavePlan("producer", "write", key, "generation", 2, 1, (1, 4))


def test_restore_verifies_data_and_copies_to_the_requested_pages() -> None:
    store, transfer = _Store(), _Transfer()
    worker = UserStoreWorker(store, transfer)
    saved = worker.stage_snapshot(_save_plan())
    assert saved.success and saved.manifest is not None
    plan = SnapshotLoadPlan("consumer", "read", saved.manifest, (3, 2))
    receipt = worker.restore_snapshot(plan)
    assert receipt.success and receipt.operation_id == "read"
    assert receipt.block_ids == (3, 2)
    assert transfer.restored == {(3, 2): (b"kk", b"vv")}

    for payloads in ((b"xx", b"vv"), (b"x", b"vv")):
        store.payloads[saved.manifest.generation] = payloads
        receipt = worker.restore_snapshot(replace(plan, block_ids=(5, 6)))
        assert not receipt.success and receipt.load_failure == "corrupt"
        assert (5, 6) not in transfer.restored


def test_missing_local_generation_is_reported_without_device_access() -> None:
    store, transfer = LocalHostSnapshotStore(64), _Transfer()
    worker = UserStoreWorker(store, transfer)
    saved = worker.stage_snapshot(_save_plan())
    assert saved.success and saved.manifest is not None
    assert store.discard(saved.manifest.generation)

    receipt = worker.restore_snapshot(SnapshotLoadPlan("consumer", "read", saved.manifest, (3, 2)))
    assert not receipt.success and receipt.load_failure == "missing"
    assert not transfer.restored


def test_indeterminate_read_failure_allows_the_same_generation_to_retry() -> None:
    store, transfer = _Store(), _Transfer()
    worker = UserStoreWorker(store, transfer)
    saved = worker.stage_snapshot(_save_plan())
    assert saved.success and saved.manifest is not None
    plan = SnapshotLoadPlan("consumer", "read", saved.manifest, (3, 2))

    store.read_error = TimeoutError()
    failed = worker.restore_snapshot(plan)
    assert not failed.success and failed.load_failure is None and failed.error
    assert not transfer.restored
    store.read_error = None
    assert worker.restore_snapshot(replace(plan, operation_id="retry")).success


def test_incompatible_layout_and_over_budget_plan_fail_before_backend_read() -> None:
    store, transfer = _Store(), _Transfer()
    saved = UserStoreWorker(store, transfer).stage_snapshot(_save_plan())
    assert saved.manifest is not None

    plan = SnapshotLoadPlan("consumer", "read", saved.manifest, (5, 2))
    incompatible = replace(plan, manifest=replace(saved.manifest, layout_id="other"))
    assert not UserStoreWorker(store, transfer).restore_snapshot(incompatible).success
    assert not UserStoreWorker(store, transfer, max_snapshot_bytes=3).restore_snapshot(plan).success
    malformed = replace(plan, manifest=replace(saved.manifest, digests=()))
    receipt = UserStoreWorker(store, transfer).restore_snapshot(malformed)
    assert not receipt.success and receipt.load_failure is None
    assert store.reads == 0 and not transfer.restored


def test_unconfirmed_device_drain_never_reports_safe_failure() -> None:
    store, transfer = _Store(), _Transfer()
    worker = UserStoreWorker(store, transfer)
    saved = worker.stage_snapshot(_save_plan())
    assert saved.manifest is not None
    transfer.drain_fails = True

    with pytest.raises(UserStoreDrainError, match="device lost"):
        worker.restore_snapshot(SnapshotLoadPlan("consumer", "read", saved.manifest, (3, 2)))
