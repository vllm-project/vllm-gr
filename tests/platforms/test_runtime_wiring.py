# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Production plugin routing with synthetic platform identities and native hooks."""

from unittest.mock import Mock

import pytest

import vllm_gr.platforms as table
from tests.helpers.native_platform import native_platform
from vllm_gr import patch, plugin
from vllm_gr.engine import startup
from vllm_gr.platforms import compat

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _synthetic_platform(device_type: str) -> object:
    return (
        native_platform("CUDA", "cuda")
        if device_type == "cuda"
        else native_platform("OOT", device_type)
    )


@pytest.mark.parametrize("device_type", ["cuda", "vendor"])  # type: ignore[misc]
def test_plugin_routes_validation_and_patches_through_selected_integration(
    monkeypatch: pytest.MonkeyPatch, device_type: str
) -> None:
    import vllm.platforms

    monkeypatch.setattr(vllm.platforms, "current_platform", _synthetic_platform(device_type))
    events: list[str] = []

    def hook(name: str, result: object) -> Mock:
        def invoke(*args: object, **kwargs: object) -> object:
            events.append(name)
            return result

        return Mock(side_effect=invoke)

    monkeypatch.setattr(startup, "configure_model_runner_default", hook("defaults", None))
    if device_type == "cuda":
        monkeypatch.setattr(compat, "check_vllm_runtime", hook("environment", {}))
        activate = Mock(wraps=table.get_current_gr_platform)
    else:
        integration = Mock(backend_id="vendor")
        integration.check_environment = hook("environment", {})
        integration.prepare_gr_engine = hook("prepare", 1)
        activate = Mock(return_value=integration)
    monkeypatch.setattr(table, "get_current_gr_platform", activate)
    beam = hook("beam", 1)
    monkeypatch.setattr(patch, "_apply_gr_beam_patches", beam)
    monkeypatch.setattr(patch, "get_last_beam_patch_report", lambda: None)
    for _ in range(2):
        events.clear()
        activate.reset_mock()
        state = plugin.initialize_runtime()
        activate.assert_called_once_with()
        assert events == [
            "defaults",
            "environment",
            *(["prepare"] if device_type == "vendor" else []),
            "beam",
        ]
        assert state == {
            "patch_count": 2 if device_type == "vendor" else 1,
            "patches": {},
            "attention_selector": True,
        }
        beam.assert_called_with()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "platform_name,placement", [("ROCM", "cuda"), ("CPU", "cpu"), ("UNSPECIFIED", "")]
)
def test_ordinary_vllm_startup_on_platform_without_gr(
    monkeypatch: pytest.MonkeyPatch, platform_name: str, placement: str
) -> None:
    import vllm.platforms

    from vllm_gr.platforms.errors import UnsupportedBackendError

    monkeypatch.setattr(
        vllm.platforms,
        "current_platform",
        native_platform(platform_name, placement),
    )
    defaults = Mock()
    monkeypatch.setattr(startup, "configure_model_runner_default", defaults)
    plugin.register()
    with pytest.raises(UnsupportedBackendError):
        plugin.initialize_runtime()
    defaults.assert_not_called()


def test_environment_failure_prevents_runtime_patch_installation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.platforms

    monkeypatch.setattr(vllm.platforms, "current_platform", _synthetic_platform("cuda"))
    monkeypatch.setattr(startup, "configure_model_runner_default", lambda: None)
    monkeypatch.setattr(compat, "check_vllm_runtime", Mock(side_effect=RuntimeError("version")))
    install = Mock()
    monkeypatch.setattr(patch, "re_apply_patches", install)
    with pytest.raises(RuntimeError, match="version"):
        plugin.initialize_runtime()
    install.assert_not_called()


def test_partial_platform_failure_stops_common_plan_and_retains_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = RuntimeError("native worker hook failed")
    integration = Mock(backend_id="vendor")
    integration.prepare_gr_engine.side_effect = failure
    monkeypatch.setattr(table, "get_current_gr_platform", lambda: integration)
    beam = Mock()
    monkeypatch.setattr(patch, "_apply_gr_beam_patches", beam)
    with pytest.raises(RuntimeError, match="backend 'vendor'.*partial.*restart") as raised:
        patch.re_apply_patches()
    assert raised.value.__cause__ is failure
    integration.prepare_gr_engine.assert_called_once_with()
    beam.assert_not_called()
