# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import os
from importlib import import_module
from unittest import mock

import pytest

from vllm_gr.patch import (
    BeamPatch,
    BeamPatchInitializationError,
    BeamPatchReport,
    BeamPatchResult,
    BeamPatchStatus,
)


def test_patch_plans_preserve_process_responsibilities() -> None:
    from vllm_gr.patch import _engine_core_beam_patches, _required_beam_patches

    frontend_patches = [patch.name for patch in _required_beam_patches()]
    engine_core_patches = [patch.name for patch in _engine_core_beam_patches()]

    assert frontend_patches == [
        "flat_logprobs",
        "openai_beam_search",
        "chat_sampling_conversion",
        "engine_args",
        "batch_and_fork",
    ]
    assert engine_core_patches == [
        "engine_core_requests",
        "scheduler",
    ]
    assert set(frontend_patches).isdisjoint(engine_core_patches)


@pytest.mark.l1  # type: ignore[misc]
def test_flat_logprobs_patch_preserves_offsets_and_optional_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from itertools import repeat

    from vllm.logprobs import FlatLogprobs

    from vllm_gr.v1.engine.logprobs_patch import (
        patch_flat_logprobs,
        validate_flat_logprobs_patch,
    )

    monkeypatch.setattr(FlatLogprobs, "append_fast", FlatLogprobs.append_fast)
    patch_flat_logprobs()
    assert validate_flat_logprobs_patch() is None

    flat = FlatLogprobs()
    flat.append_fast([], [], iter(()), iter(()))
    flat.append_fast([2, 3], [-0.25, -0.5], repeat(1), iter(["b", "c"]))
    flat.append_fast([7], [-1.0], None, None)

    assert flat.start_indices == [0, 0, 2]
    assert flat.end_indices == [0, 2, 3]
    assert flat.token_ids == [2, 3, 7]
    assert flat.logprobs == [-0.25, -0.5, -1.0]
    assert flat.ranks == [1, 1, None]
    assert flat.decoded_tokens == ["b", "c", None]


def test_runtime_patch_order_preserves_ascend_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_gr.patch as runtime_patch
    import vllm_gr.platforms as table
    from tests.helpers.ascend_platform import AscendGRPlatform
    from vllm_gr.platforms.ascend import config_compat, spawn_patch

    monkeypatch.setattr(table, "get_current_gr_platform", AscendGRPlatform)
    call_order: list[str] = []

    def apply_npu_spawn() -> int:
        call_order.append("npu_spawn")
        return 1

    def sanitize(cls: object) -> int:
        call_order.append("sanitize")
        return 1

    def apply_beam(integration: AscendGRPlatform) -> int:
        assert isinstance(integration, AscendGRPlatform)
        call_order.append("beam")
        return 1

    monkeypatch.setattr(
        spawn_patch,
        "apply_npu_spawn_patch",
        apply_npu_spawn,
    )
    monkeypatch.setattr(
        config_compat,
        "apply_engine_core_config_sanitizer",
        sanitize,
    )
    monkeypatch.setattr(
        runtime_patch,
        "_apply_gr_beam_patches",
        apply_beam,
    )

    assert runtime_patch._apply_patches(force=True) == 2
    assert call_order == ["npu_spawn", "sanitize", "beam"]


def test_optional_patch_count_tracks_actual_installation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_gr.patch as runtime_patch
    from vllm_gr.platforms.interface import GRPlatform
    from vllm_gr.v1.worker import sliced_logits_patch

    monkeypatch.setattr(
        runtime_patch,
        "initialize_required_beam_patches",
        lambda: BeamPatchReport(()),
    )
    monkeypatch.setattr(
        sliced_logits_patch,
        "apply_sliced_logits_patch",
        mock.Mock(side_effect=(True, False)),
    )

    integration = GRPlatform()
    assert runtime_patch._apply_gr_beam_patches(integration) == 1
    assert runtime_patch._apply_gr_beam_patches(integration) == 0


def test_initialization_applies_required_patch_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_gr.patch as runtime_patch

    state = {"installed": False}
    apply = mock.Mock(side_effect=lambda: state.update(installed=True))
    patch = BeamPatch(
        "beam",
        apply,
        lambda: None if state["installed"] else "not installed",
    )
    monkeypatch.setattr(runtime_patch, "_required_beam_patches", lambda: (patch,))

    first = runtime_patch.initialize_required_beam_patches()
    second = runtime_patch.initialize_required_beam_patches()

    apply.assert_called_once_with()
    assert state["installed"] is True
    assert first.applied_count == 1
    assert first.results[0].status is BeamPatchStatus.APPLIED
    assert second.results[0].status is BeamPatchStatus.ALREADY_APPLIED


def test_required_failures_are_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_gr.patch as runtime_patch

    later_apply = mock.Mock()

    def fail() -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        runtime_patch,
        "_required_beam_patches",
        lambda: (
            BeamPatch("broken", fail, lambda: "not installed"),
            BeamPatch("later", later_apply, lambda: "not installed"),
        ),
    )

    with pytest.raises(BeamPatchInitializationError, match="broken.*boom") as exc_info:
        runtime_patch.initialize_required_beam_patches()

    later_apply.assert_not_called()
    assert exc_info.value.report.results[-1].status is BeamPatchStatus.FAILED
    assert runtime_patch.get_last_beam_patch_report() is exc_info.value.report

    monkeypatch.setattr(
        runtime_patch,
        "_required_beam_patches",
        lambda: (BeamPatch("broken", lambda: None, lambda: "still missing"),),
    )

    with pytest.raises(
        BeamPatchInitializationError,
        match="broken.*still missing",
    ):
        runtime_patch.initialize_required_beam_patches()


def test_engine_core_child_uses_minimal_authoritative_initialization_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_gr.patch as runtime_patch
    from vllm_gr import platforms
    from vllm_gr.v1.engine import engine_core_patch

    calls: list[str] = []

    def initialize() -> BeamPatchReport:
        calls.append("initialize")
        return BeamPatchReport(())

    def original_run(*args: object, **kwargs: object) -> None:
        calls.append("run")

    platform = mock.Mock(backend_id="cuda")
    monkeypatch.setattr(platforms, "get_current_gr_platform", mock.Mock(return_value=platform))
    monkeypatch.setattr(runtime_patch, "initialize_engine_core_beam_patches", initialize)
    monkeypatch.setattr(engine_core_patch, "_run_engine_core_active", False)
    monkeypatch.setattr(
        engine_core_patch.run_engine_core,
        "_original_run_engine_core",
        original_run,
        raising=False,
    )

    engine_core_patch.run_engine_core()

    assert calls == ["initialize", "run"]
    platform.prepare_gr_engine.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_engine_core_child_prepares_vendor_delegate_before_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.engine.core import EngineCoreProc

    import vllm_gr.patch as runtime_patch
    from vllm_gr import platforms
    from vllm_gr.v1.engine import engine_core_patch

    calls: list[str] = []

    def native_entry(**kwargs: object) -> None:
        assert kwargs == {"dp_rank": 1, "local_dp_rank": 0}
        calls.append("native")

    def prepare() -> int:
        calls.append("prepare")
        captured = EngineCoreProc.run_engine_core

        def vendor_entry(**kwargs: object) -> None:
            calls.append("vendor")
            captured(**kwargs)

        monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(vendor_entry))
        return 1

    platform = mock.Mock(backend_id="mlu", prepare_gr_engine=prepare)
    monkeypatch.setattr(platforms, "get_current_gr_platform", mock.Mock(return_value=platform))
    monkeypatch.setattr(
        runtime_patch, "initialize_engine_core_beam_patches", lambda: calls.append("initialize")
    )
    monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(native_entry))
    monkeypatch.setattr(engine_core_patch, "_run_engine_core_active", False)
    monkeypatch.delattr(
        engine_core_patch.run_engine_core, "_original_run_engine_core", raising=False
    )

    engine_core_patch.run_engine_core(dp_rank=1)

    assert calls == ["prepare", "initialize", "vendor", "native"]


def test_plugin_exposes_simple_per_patch_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    startup = import_module("vllm_gr.engine.startup")
    table = import_module("vllm_gr.platforms")
    plugin = import_module("vllm_gr.plugin")
    runtime_patch = import_module("vllm_gr.patch")

    report = BeamPatchReport((BeamPatchResult("flat_logprobs", BeamPatchStatus.APPLIED),))
    integration = mock.Mock()
    monkeypatch.setattr(startup, "configure_model_runner_default", mock.Mock())
    monkeypatch.setattr(table, "get_current_gr_platform", mock.Mock(return_value=integration))
    reapply = mock.Mock(return_value=1)
    monkeypatch.setattr(runtime_patch, "re_apply_patches", reapply)
    monkeypatch.setattr(
        runtime_patch,
        "get_last_beam_patch_report",
        mock.Mock(return_value=report),
    )

    state = plugin.initialize_runtime()

    integration.check_environment.assert_called_once_with()
    reapply.assert_called_once_with(integration=integration)
    assert state == {
        "patch_count": 1,
        "patches": {"flat_logprobs": "applied"},
    }


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("missing", "intact"),
    [("update_from_output", "schedule"), ("schedule", "update_from_output")],
)
def test_scheduler_plan_repairs_partial_install(
    monkeypatch: pytest.MonkeyPatch, missing: str, intact: str
) -> None:
    from inspect import unwrap

    from vllm.v1.core.sched import scheduler as native

    from vllm_gr import patch

    class IsolatedScheduler(native.Scheduler):  # type: ignore[misc]
        pass

    original = {name: unwrap(getattr(native.Scheduler, name)) for name in (missing, intact)}
    for name, method in original.items():
        monkeypatch.setattr(IsolatedScheduler, name, method)
    monkeypatch.setattr(native, "Scheduler", IsolatedScheduler)
    monkeypatch.setattr(patch, "_LAST_BEAM_PATCH_REPORT", None)
    scheduler_patch = next(p for p in patch._engine_core_beam_patches() if p.name == "scheduler")

    def install() -> BeamPatchStatus:
        return patch._initialize_beam_patch_plan((scheduler_patch,)).results[0].status

    assert install() is BeamPatchStatus.APPLIED
    surviving_wrapper = getattr(IsolatedScheduler, intact)
    monkeypatch.setattr(IsolatedScheduler, missing, original[missing])
    assert scheduler_patch.verify() is not None
    assert install() is BeamPatchStatus.APPLIED
    assert getattr(IsolatedScheduler, missing).__wrapped__ is original[missing]
    assert getattr(IsolatedScheduler, intact) is surviving_wrapper
    assert install() is BeamPatchStatus.ALREADY_APPLIED


def test_npu_spawn_patch_wraps_upstream_force_spawn_and_both_bindings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.utils import system_utils
    from vllm.v1.executor import multiproc_executor

    from vllm_gr.platforms.ascend import spawn_patch

    upstream_calls: list[str] = []

    def upstream() -> None:
        upstream_calls.append("upstream")

    monkeypatch.setattr(system_utils, "_maybe_force_spawn", upstream)
    monkeypatch.setattr(multiproc_executor, "_maybe_force_spawn", upstream)

    assert spawn_patch.apply_npu_spawn_patch() is True
    wrapped = system_utils._maybe_force_spawn
    assert multiproc_executor._maybe_force_spawn is wrapped
    assert hasattr(wrapped, "_vllm_gr_npu_spawn_original")

    monkeypatch.setattr(spawn_patch, "_npu_is_initialized", lambda: False)
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    wrapped()
    assert upstream_calls == ["upstream"]
    assert "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ

    # Re-applying over the wrapped target must not stack another layer.
    assert spawn_patch.apply_npu_spawn_patch() is False
    assert system_utils._maybe_force_spawn is wrapped

    # A later native import can restore the directly imported executor alias.
    monkeypatch.setattr(multiproc_executor, "_maybe_force_spawn", upstream)
    assert spawn_patch.apply_npu_spawn_patch() is True
    assert system_utils._maybe_force_spawn is wrapped
    assert multiproc_executor._maybe_force_spawn is wrapped
    assert spawn_patch.apply_npu_spawn_patch() is False


def test_npu_spawn_patch_forces_spawn_only_when_npu_initialized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.platforms.ascend import spawn_patch

    monkeypatch.setattr(spawn_patch, "_npu_is_initialized", lambda: True)
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    spawn_patch._force_spawn_if_npu_initialized()
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"

    # An explicit spawn choice or an uninitialized NPU leaves the env alone.
    spawn_patch._force_spawn_if_npu_initialized()
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"

    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    monkeypatch.setattr(spawn_patch, "_npu_is_initialized", lambda: False)
    spawn_patch._force_spawn_if_npu_initialized()
    assert "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ


@pytest.mark.parametrize(
    ("class_name", "method_name"),
    [
        ("AsyncMPClient", "submit_gr_session_async"),
        ("SyncMPClient", "submit_gr_session"),
        ("InprocClient", "submit_gr_session"),
        ("InprocClient", "get_output"),
        ("InprocClient", "add_request"),
        ("InprocClient", "abort_requests"),
        ("InprocClient", "shutdown"),
    ],
)  # type: ignore[misc]
def test_client_validator_rejects_missing_client_patch(
    monkeypatch: pytest.MonkeyPatch, class_name: str, method_name: str
) -> None:
    from vllm.v1.engine import core_client

    from vllm_gr.v1.engine.core_client_patch import (
        apply_engine_client_patches,
        validate_engine_clients_patch,
    )

    apply_engine_client_patches()
    assert validate_engine_clients_patch() is None
    monkeypatch.delattr(getattr(core_client, class_name), method_name)
    assert validate_engine_clients_patch() == "EngineCore client methods are not fully installed"


@pytest.mark.parametrize(
    ("class_name", "method_name"),
    [
        ("AsyncLLM", "submit_gr_session"),
        ("AsyncLLM", "_add_request"),
        ("LLMEngine", "add_request"),
    ],
)  # type: ignore[misc]
def test_async_llm_validator_rejects_missing_merged_submission(
    monkeypatch: pytest.MonkeyPatch, class_name: str, method_name: str
) -> None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_gr.v1.engine.core_client_patch import (
        apply_async_llm_patches,
        validate_async_llm_patch,
    )

    apply_async_llm_patches()
    assert validate_async_llm_patch() is None
    owner = {"AsyncLLM": AsyncLLM, "LLMEngine": LLMEngine}[class_name]
    monkeypatch.delattr(owner, method_name)
    assert validate_async_llm_patch() == "GR frontend lifecycle methods are not fully installed"


pytestmark = pytest.mark.cpu_test
