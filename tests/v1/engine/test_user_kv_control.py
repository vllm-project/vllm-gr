# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Live User KV hot-user updates through EngineCore and the offline API."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from vllm_gr.entrypoints.llm import GRLLM
from vllm_gr.v1.engine.hot_update import (
    install_core_hot_update_hooks,
    set_user_kv_hot_users,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _core(cache: object | None) -> SimpleNamespace:
    scheduler = SimpleNamespace()
    if cache is not None:
        scheduler._gr_user_kv_cache = cache
    return SimpleNamespace(scheduler=scheduler)


def test_set_user_kv_hot_users_reports_the_live_allowlist() -> None:
    cache = Mock()
    cache.hot_users = frozenset({"a", "b"})
    cache.hot_user_count = 2
    core = _core(cache)

    result = set_user_kv_hot_users(core, ["a", "b"])

    cache.set_hot_users.assert_called_once_with(["a", "b"])
    assert result == {"ok": True, "all_users": False, "hot_user_count": 2}


def test_set_user_kv_hot_users_can_restore_all_user_residency() -> None:
    cache = Mock()
    cache.hot_users = None
    cache.hot_user_count = None

    result = set_user_kv_hot_users(_core(cache), None)

    cache.set_hot_users.assert_called_once_with(None)
    assert result == {"ok": True, "all_users": True, "hot_user_count": None}


def test_set_user_kv_hot_users_reports_missing_directory_and_invalid_updates() -> None:
    missing = set_user_kv_hot_users(_core(None), ["a"])
    assert missing["ok"] is False and missing["error_type"] == "invalid"

    cache = Mock()
    cache.set_hot_users.side_effect = ValueError("hot_users must not contain duplicates")
    invalid = set_user_kv_hot_users(_core(cache), ["a", "a"])
    assert invalid == {
        "ok": False,
        "error": "hot_users must not contain duplicates",
        "error_type": "invalid",
    }


def test_install_core_hot_update_hooks_keeps_the_utility_identity() -> None:
    class Core:
        pass

    install_core_hot_update_hooks(Core)
    first = getattr(Core, "set_user_kv_hot_users")
    install_core_hot_update_hooks(Core)
    assert getattr(Core, "set_user_kv_hot_users") is first
    assert first is set_user_kv_hot_users


def test_grllm_routes_hot_user_updates_through_both_engine_clients() -> None:
    client = Mock()
    client.call_utility.return_value = {"ok": True}
    llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=client))
    GRLLM.set_user_kv_hot_users(cast(Any, llm), ["a"])
    client.call_utility.assert_called_once_with("set_user_kv_hot_users", ["a"])

    core = Mock()
    core.set_user_kv_hot_users.return_value = {"ok": True}
    inproc_client = SimpleNamespace(engine_core=core)
    llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=inproc_client))
    GRLLM.set_user_kv_hot_users(cast(Any, llm), None)
    core.set_user_kv_hot_users.assert_called_once_with(None)

    client.call_utility.return_value = {
        "ok": False,
        "error": "set_user_kv_hot_users requires gr.user_kv.enabled",
        "error_type": "invalid",
    }
    llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=client))
    with pytest.raises(ValueError, match="gr.user_kv.enabled"):
        GRLLM.set_user_kv_hot_users(cast(Any, llm), ["a"])
