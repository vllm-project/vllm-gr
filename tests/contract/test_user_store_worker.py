# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from dataclasses import replace
from unittest.mock import Mock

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


def _worker() -> tuple[UserStoreWorker, Mock, Mock, SnapshotLoadPlan]:
    store, transfer = Mock(), Mock(layout_id="test-layout")
    transfer.payload_sizes.return_value = (2, 2)
    transfer.copy_to_host.return_value = store.batch_get.return_value = (b"kk", b"vv")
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
