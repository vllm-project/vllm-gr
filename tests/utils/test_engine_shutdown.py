# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_gr.entrypoints.common.lifecycle import shutdown_sync_engine


@pytest.mark.parametrize(  # type: ignore[misc]
    "configured, expected", [(0, None), (1, 1), (10, 10), (30, 30)]
)
def test_sync_core_shutdown_receives_configured_drain_budget(
    configured: int, expected: int | None
) -> None:
    core = SimpleNamespace(shutdown=Mock())
    engine = SimpleNamespace(
        engine_core=core, vllm_config=SimpleNamespace(shutdown_timeout=configured)
    )

    shutdown_sync_engine(engine)

    core.shutdown.assert_called_once_with(timeout=expected)


@pytest.mark.parametrize("drain,override,expected", [(0, None, 15), (0, "23", 23), (3, "23", 3)])  # type: ignore[misc]
def test_ascend_engine_cleanup_window(
    monkeypatch: pytest.MonkeyPatch, drain: int, override: str | None, expected: int
) -> None:
    from vllm.v1.engine.utils import get_engine_process_shutdown_timeout

    from vllm_gr.platforms.npu import runtime, spawn_patch
    from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

    monkeypatch.setattr(runtime, "install_npu_allocator_compat", lambda: False)
    monkeypatch.setattr(spawn_patch, "apply_npu_spawn_patch", lambda: False)
    key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    monkeypatch.setenv(key, override or "")
    if override is None:
        monkeypatch.delenv(key)
    AscendGRPlatform().prepare_gr_engine()
    # The async API server passes the configured request timeout explicitly.
    assert get_engine_process_shutdown_timeout(drain, drain) == expected
    core = SimpleNamespace(shutdown=Mock())
    config = SimpleNamespace(
        shutdown_timeout=drain, device_config=SimpleNamespace(device_type="npu")
    )
    shutdown_sync_engine(SimpleNamespace(engine_core=core, vllm_config=config))
    core.shutdown.assert_called_once_with(timeout=expected)


def test_sync_core_without_config_keeps_default_cleanup_window() -> None:
    core = SimpleNamespace(shutdown=Mock())

    shutdown_sync_engine(SimpleNamespace(engine_core=core))

    core.shutdown.assert_called_once_with(timeout=None)


def test_engine_owned_shutdown_keeps_its_protocol() -> None:
    engine = SimpleNamespace(
        shutdown=Mock(),
        engine_core=SimpleNamespace(shutdown=Mock()),
        vllm_config=SimpleNamespace(shutdown_timeout=10),
    )

    shutdown_sync_engine(engine)

    engine.shutdown.assert_called_once_with()
    engine.engine_core.shutdown.assert_not_called()


def test_shutdown_error_is_not_retried_without_the_budget() -> None:
    shutdown = Mock(side_effect=RuntimeError("shutdown failed"))
    engine = SimpleNamespace(
        engine_core=SimpleNamespace(shutdown=shutdown),
        vllm_config=SimpleNamespace(shutdown_timeout=10),
    )

    with pytest.raises(RuntimeError, match="shutdown failed"):
        shutdown_sync_engine(engine)

    shutdown.assert_called_once_with(timeout=10)


pytestmark = pytest.mark.cpu_test
