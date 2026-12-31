# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Live User KV hot-user updates through EngineCore and the offline API."""

from __future__ import annotations

from collections import UserList
from collections.abc import Callable
from types import MethodType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest

from vllm_gr.entrypoints.llm import GRLLM
from vllm_gr.v1.engine.core_client import GRInprocClient
from vllm_gr.v1.engine.hot_update import (
    set_user_kv_hot_users,
    update_user_kv_hot_users,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _core(cache: object | None) -> SimpleNamespace:
    scheduler = SimpleNamespace()
    if cache is not None:
        scheduler._gr_user_kv_cache = cache
    return SimpleNamespace(scheduler=scheduler)


def _policy_cache(*, requested: frozenset[str] | None, pending: bool) -> Mock:
    cache = Mock()
    cache.requested_hot_users = requested
    cache.requested_hot_user_count = None if requested is None else len(requested)
    cache.has_pending_policy = pending
    return cache


def _grllm_with_engine_client(engine_core: object) -> Any:
    llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=engine_core))
    llm._call_user_kv_utility = MethodType(GRLLM._call_user_kv_utility, llm)
    return llm


def test_set_user_kv_hot_users_queues_the_requested_policy() -> None:
    cache = _policy_cache(requested=frozenset({"a", "b"}), pending=True)
    result = set_user_kv_hot_users(_core(cache), ["a", "b"])
    cache.request_hot_users.assert_called_once_with(["a", "b"])
    assert result == {
        "ok": True,
        "hot_user_policy": True,
        "hot_user_count": 2,
        "pending": True,
    }


def test_set_user_kv_hot_users_can_disable_policy_residency() -> None:
    cache = _policy_cache(requested=None, pending=False)
    result = set_user_kv_hot_users(_core(cache), None)
    cache.request_hot_users.assert_called_once_with(None)
    assert result == {
        "ok": True,
        "hot_user_policy": False,
        "hot_user_count": None,
        "pending": False,
    }


def test_update_user_kv_hot_users_queues_promotions_and_demotions() -> None:
    cache = _policy_cache(requested=frozenset({"b"}), pending=True)
    result = update_user_kv_hot_users(_core(cache), ["b"], ["a"])
    cache.request_hot_user_update.assert_called_once_with(add=["b"], remove=["a"])
    assert result == {
        "ok": True,
        "hot_user_policy": True,
        "hot_user_count": 1,
        "pending": True,
    }


def test_hot_user_updates_report_missing_directory_and_invalid_input() -> None:
    missing = set_user_kv_hot_users(_core(None), ["a"])
    assert missing["ok"] is False and missing["error_type"] == "invalid"
    missing_update = update_user_kv_hot_users(_core(None), ["a"], [])
    assert missing_update["ok"] is False and missing_update["error_type"] == "invalid"

    cache = Mock()
    cache.request_hot_users.side_effect = ValueError("hot_users must not contain duplicates")
    invalid = set_user_kv_hot_users(_core(cache), ["a", "a"])
    assert invalid == {
        "ok": False,
        "error": "hot_users must not contain duplicates",
        "error_type": "invalid",
    }

    cache = Mock()
    cache.request_hot_user_update.side_effect = ValueError(
        "user IDs cannot be added and removed in the same hot-user update"
    )
    invalid_update = update_user_kv_hot_users(_core(cache), ["a"], ["a"])
    assert invalid_update["ok"] is False
    assert invalid_update["error_type"] == "invalid"


def test_core_classes_expose_hot_user_utility_methods() -> None:
    from vllm_gr.v1.engine.core import GREngineCore
    from vllm_gr.v1.engine.core_proc import GREngineCoreProc

    for core_class in (GREngineCore, GREngineCoreProc):
        assert core_class.set_user_kv_hot_users is set_user_kv_hot_users
        assert core_class.update_user_kv_hot_users is update_user_kv_hot_users


def test_grllm_routes_hot_user_updates_through_both_engine_clients() -> None:
    client = Mock()
    client.call_utility.return_value = {"ok": True}
    llm = _grllm_with_engine_client(client)
    GRLLM.set_user_kv_hot_users(cast(Any, llm), ["a"])
    client.call_utility.assert_called_once_with("set_user_kv_hot_users", ["a"])

    client.reset_mock()
    GRLLM.promote_user_kv_hot_users(cast(Any, llm), ["a", "b"])
    client.call_utility.assert_called_once_with("update_user_kv_hot_users", ["a", "b"], [])
    client.reset_mock()
    GRLLM.demote_user_kv_hot_users(cast(Any, llm), ["a"])
    client.call_utility.assert_called_once_with("update_user_kv_hot_users", [], ["a"])

    core = Mock()
    core.set_user_kv_hot_users.return_value = {"ok": True}
    core.update_user_kv_hot_users.return_value = {"ok": True}
    with patch("vllm_gr.v1.engine.core_client.GREngineCore", return_value=core):
        inproc_client = GRInprocClient(Mock(), Mock(), False)
    llm = _grllm_with_engine_client(inproc_client)
    GRLLM.set_user_kv_hot_users(cast(Any, llm), None)
    core.set_user_kv_hot_users.assert_called_once_with(None)
    GRLLM.promote_user_kv_hot_users(cast(Any, llm), ["a"])
    core.update_user_kv_hot_users.assert_called_once_with(["a"], [])

    client.call_utility.return_value = {
        "ok": False,
        "error": "set_user_kv_hot_users requires gr.user_kv.enabled",
        "error_type": "invalid",
    }
    llm = _grllm_with_engine_client(client)
    with pytest.raises(ValueError, match="gr.user_kv.enabled"):
        GRLLM.set_user_kv_hot_users(cast(Any, llm), ["a"])


def test_grllm_requires_client_utility_dispatch() -> None:
    core = Mock()
    llm = _grllm_with_engine_client(SimpleNamespace(engine_core=core))
    with pytest.raises(RuntimeError, match="call_utility"):
        GRLLM.set_user_kv_hot_users(cast(Any, llm), ["a"])
    core.set_user_kv_hot_users.assert_not_called()


@pytest.mark.parametrize(
    "factory",
    [list, tuple, UserList],
    ids=["list", "tuple", "userlist"],
)  # type: ignore[misc]
def test_grllm_hot_user_methods_accept_sequences(
    factory: Callable[[list[str]], Any],
) -> None:
    client = Mock()
    client.call_utility.return_value = {"ok": True}
    llm = _grllm_with_engine_client(client)

    GRLLM.set_user_kv_hot_users(cast(Any, llm), factory(["a", "b"]))
    client.call_utility.assert_called_once_with("set_user_kv_hot_users", ["a", "b"])
    client.reset_mock()

    GRLLM.promote_user_kv_hot_users(cast(Any, llm), factory(["c"]))
    client.call_utility.assert_called_once_with("update_user_kv_hot_users", ["c"], [])
    client.reset_mock()

    GRLLM.demote_user_kv_hot_users(cast(Any, llm), factory(["a"]))
    client.call_utility.assert_called_once_with("update_user_kv_hot_users", [], ["a"])


def test_grllm_hot_user_methods_still_reject_strings() -> None:
    client = Mock()
    llm = _grllm_with_engine_client(client)
    calls: tuple[Callable[[], None], ...] = (
        lambda: GRLLM.set_user_kv_hot_users(cast(Any, llm), "a"),
        lambda: GRLLM.promote_user_kv_hot_users(cast(Any, llm), "a"),
        lambda: GRLLM.demote_user_kv_hot_users(cast(Any, llm), "a"),
    )
    for call in calls:
        with pytest.raises(ValueError, match="nonempty user IDs"):
            call()
    client.call_utility.assert_not_called()
