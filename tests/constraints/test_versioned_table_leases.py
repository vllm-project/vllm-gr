# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Versioned table leases protect active execution across an online reload."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_gr.constraints import versioned_table
from vllm_gr.constraints.versioned_table import (
    INITIAL_CONSTRAINT_VERSION,
    VersionedConstraintTable,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _backend(digest: str) -> Mock:
    return Mock(
        info=SimpleNamespace(table_metadata=SimpleNamespace(trie_count=2, artifact_digest=digest)),
        vocab_slice=None,
    )


def test_current_switch_waits_for_every_lease_before_retiring() -> None:
    old, new = _backend("old"), _backend("new")
    events: list[str] = []
    old.close.side_effect = lambda: events.append("close")
    table = VersionedConstraintTable(
        old,
        loader=lambda _: new,
        retention_seconds=0,
        before_release=lambda: events.append("sync"),
    )
    try:
        first_version, first = table.acquire()
        second_version, second = table.acquire()
        assert (first_version, first) == (INITIAL_CONSTRAINT_VERSION, old)
        assert (second_version, second) == (first_version, old)

        table.reload("new", "v2")
        assert table.get() is new
        assert table.get(first_version) is old
        assert events == []
        new_version, backend = table.acquire()
        assert (new_version, backend) == ("v2", new)

        table.release(first_version)
        assert table.get(first_version) is old
        old.close.assert_not_called()
        table.release(second_version)
        assert events == ["sync", "close"]
        assert first_version not in table.tables

        table.release(new_version)
        new.close.assert_not_called()
        with pytest.raises(RuntimeError, match="no active lease"):
            table.release(new_version)
    finally:
        table.close()
    old.close.assert_called_once()
    new.close.assert_called_once()


def test_release_before_expiry_respects_retention(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(versioned_table, "time", SimpleNamespace(monotonic=lambda: now[0]))
    old, new = _backend("old"), _backend("new")
    table = VersionedConstraintTable(old, loader=lambda _: new, retention_seconds=5)
    try:
        version, _ = table.acquire()
        table.reload("new", "v2")
        now[0] = 2.0
        table.release(version)
        assert table.get(version) is old
        now[0] = 5.0
        assert table.get() is new
        old.close.assert_called_once()
        assert version not in table.tables
    finally:
        table.close()


def test_rejected_version_reuse_leaves_held_and_current_backends_unchanged() -> None:
    old, new, invalid = _backend("old"), _backend("new"), _backend("invalid")
    backends = {"new": new, "invalid": invalid}
    table = VersionedConstraintTable(old, loader=backends.__getitem__, retention_seconds=0)
    try:
        version, held = table.acquire()
        table.reload("new", "v2")
        with pytest.raises(ValueError, match="different contents"):
            table.reload("invalid", "v2")
        invalid.close.assert_called_once()
        assert table.current == "v2" and table.get() is new
        assert table.get(version) is held is old
        old.close.assert_not_called()
        new.close.assert_not_called()
        table.release(version)
        old.close.assert_called_once()
    finally:
        table.close()


def test_same_digest_reactivation_reuses_held_backend() -> None:
    initial, first, second, duplicate = (
        _backend("initial"),
        _backend("first"),
        _backend("second"),
        _backend("first"),
    )
    backends = {"first": first, "second": second, "duplicate": duplicate}
    table = VersionedConstraintTable(initial, loader=backends.__getitem__, retention_seconds=0)
    try:
        table.reload("first", "v1")
        version, held = table.acquire()
        table.reload("second", "v2")
        assert table.reload("duplicate", "v1") is held is first
        duplicate.close.assert_called_once()
        assert table.current == "v1" and table.get() is first
        table.release(version)
        first.close.assert_not_called()
    finally:
        table.close()
    first.close.assert_called_once()
