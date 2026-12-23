# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from vllm.v1.engine import UtilityOutput
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.core_client import _process_utility_output

from vllm_gr.config.models import GRConfig, UserKVConfig
from vllm_gr.entrypoints.llm import GRLLM
from vllm_gr.v1.distributed.kv_transfer.user_store.protocol import (
    SnapshotKey,
    SnapshotManifest,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.scheduler import UserStoreScheduler
from vllm_gr.v1.engine.core import invalidate_user_kv_snapshot

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("inproc", [False, True])  # type: ignore[misc]
def test_offline_invalidation_uses_core_namespace_and_requested_version(inproc: bool) -> None:
    store = UserStoreScheduler()
    key = SnapshotKey("trusted", "salt", "user", "v1", 128, "a" * 64)
    old = SnapshotManifest(key, "old", 128, 128, "layout", (32,), ("b" * 64,))
    newer = replace(old, key=replace(key, history_version="v2"), generation="new")
    foreign = replace(old, key=replace(key, namespace="other"), generation="foreign")
    for manifest in (old, newer, foreign):
        assert store.catalog.commit(manifest, 0)
    core = SimpleNamespace(
        scheduler=SimpleNamespace(
            _gr_user_kv_cache=SimpleNamespace(namespace="trusted"),
            connector=SimpleNamespace(user_store_scheduler=store),
        )
    )
    revoke = partial(invalidate_user_kv_snapshot, core)

    def call_utility(name: str, uid: str, version: str, cache_salt: str | None) -> bool:
        assert name == "invalidate_user_kv_snapshot"
        return _utility(name, revoke, uid, version, cache_salt)

    client = (
        SimpleNamespace(engine_core=SimpleNamespace(invalidate_user_kv_snapshot=revoke))
        if inproc
        else SimpleNamespace(call_utility=call_utility)
    )
    llm = _llm(client)
    assert GRLLM.invalidate_user_kv_snapshot(llm, "user", "v1", cache_salt="salt")
    assert not GRLLM.invalidate_user_kv_snapshot(llm, "user", "v1", cache_salt="salt")
    assert store.catalog.lookup(key) is None
    assert store.catalog.lookup(newer.key) is newer
    assert store.catalog.lookup(foreign.key) is foreign


def test_scoped_invalidation_requires_an_enabled_store() -> None:
    core = SimpleNamespace(scheduler=SimpleNamespace())
    with pytest.raises(ValueError, match="requires UserStoreConnector"):
        invalidate_user_kv_snapshot(core, "user", "v1")


def _llm(client: object, connector: str | None = "UserStoreConnector") -> GRLLM:
    config = SimpleNamespace(
        _vllm_gr_parsed_config=GRConfig(user_kv=UserKVConfig(True, "trusted", 1, 1)),
        kv_transfer_config=SimpleNamespace(kv_connector=connector) if connector else None,
    )
    engine = SimpleNamespace(engine_core=client, vllm_config=config)
    return cast(GRLLM, SimpleNamespace(llm_engine=engine))


@pytest.mark.parametrize("inproc", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("uid", "version", "salt", "connector", "error"),
    [
        ("", "v1", None, "UserStoreConnector", "uid"),
        ("u", " ", None, "UserStoreConnector", "history_version"),
        ("u", "v1", 1, "UserStoreConnector", "cache_salt"),
        ("u", "v1", None, None, "requires UserStoreConnector"),
        ("u", "v1", "", "Other", "requires UserStoreConnector"),
    ],
)
def test_invalidation_rejects_before_dispatch(
    inproc: bool, uid: str, version: str, salt: object, connector: str | None, error: str
) -> None:
    dispatch = Mock()
    client = (
        SimpleNamespace(engine_core=SimpleNamespace(invalidate_user_kv_snapshot=dispatch))
        if inproc
        else SimpleNamespace(call_utility=dispatch)
    )
    llm = _llm(client, connector)
    with pytest.raises(ValueError, match=error):
        GRLLM.invalidate_user_kv_snapshot(llm, uid, version, cache_salt=cast(str | None, salt))
    dispatch.assert_not_called()


def test_invalidation_propagates_native_utility_error() -> None:
    def call_utility(name: str, *args: object) -> bool:
        return _utility(name, Mock(side_effect=RuntimeError("engine unavailable")), *args)

    llm = _llm(SimpleNamespace(call_utility=call_utility))
    with pytest.raises(Exception, match="engine unavailable") as exc:
        GRLLM.invalidate_user_kv_snapshot(llm, "u", "v1")
    assert type(exc.value) is Exception


def _utility(name: str, method: Callable[..., bool], *args: object) -> bool:
    future: Future[bool] = Future()
    EngineCoreProc._invoke_utility_method(
        name,
        partial(method, *args),
        UtilityOutput(1),
        lambda output: _process_utility_output(output, {1: future}),
    )
    return future.result(timeout=1)
