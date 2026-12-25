# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU unit tests for Ascend NPU core-limited execution lanes (Phase 1)."""

from __future__ import annotations

import builtins
from collections import namedtuple
from collections.abc import Callable
from typing import Any, cast

import pytest

from vllm_gr.platforms.npu.core_limit import (
    CoreBudget,
    CoreLimitCapability,
    NpuStreamCoreLimitScope,
    probe_core_limit_support,
    validate_lane_budgets,
)
from vllm_gr.platforms.npu.execution_lanes import (
    BoundedLaneDispatcher,
    LaneExecutionConfig,
    LaneLease,
    LaneState,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class _FakeNpuModule:
    """Minimal mock of ``torch_npu.npu`` stream and device core-limit APIs."""

    def __init__(
        self,
        *,
        device_limit: Any = None,
        initial_stream_limits: dict[Any, Any] | None = None,
        require_set_device: bool = True,
        available: bool = True,
        has_reset_api: bool = True,
        initial_device: int | None = None,
        fail_get_device_limit: bool = False,
        fail_current_device: bool = False,
        set_device_hook: Callable[[int, Callable[[int], None]], None] | None = None,
        set_stream_limit_hook: Callable[[Any, int, int, Callable[..., None]], None] | None = None,
    ) -> None:
        self.device_limit = (
            device_limit
            if device_limit is not None
            else {"cube_core_num": 20, "vector_core_num": 40}
        )
        self.stream_limits: dict[Any, Any] = dict(initial_stream_limits or {})
        self.require_set_device = require_set_device
        self.available = available
        self.initialized_devices: set[int] = set()
        self._current_device: int | None = initial_device
        if initial_device is not None:
            self.initialized_devices.add(initial_device)
        self.fail_get_device_limit = fail_get_device_limit
        self.fail_current_device = fail_current_device
        self._set_device_hook = set_device_hook
        self._set_stream_limit_hook = set_stream_limit_hook
        self.calls: list[tuple[str, Any]] = []
        if has_reset_api:
            self.reset_stream_limit = self._reset_stream_limit

    def is_available(self) -> bool:
        return self.available

    def is_initialized(self) -> bool:
        return bool(self.initialized_devices)

    def current_device(self) -> int | None:
        if self.fail_current_device:
            raise RuntimeError("current_device unavailable")
        return self._current_device

    def _default_set_device(self, device_id: int) -> None:
        self.calls.append(("set_device", device_id))
        self.initialized_devices.add(device_id)
        self._current_device = device_id

    def set_device(self, device_id: int) -> None:
        if self._set_device_hook is not None:
            self._set_device_hook(device_id, self._default_set_device)
            return
        self._default_set_device(device_id)

    def get_device_limit(self, device_id: int) -> Any:
        self.calls.append(("get_device_limit", device_id))
        if self.require_set_device and device_id not in self.initialized_devices:
            raise RuntimeError(f"NPU device {device_id} has not been initialized!")
        if self.fail_get_device_limit:
            raise RuntimeError(f"get_device_limit failed on device {device_id}")
        return self.device_limit

    def get_stream_limit(self, stream: Any) -> Any:
        self.calls.append(("get_stream_limit", stream))
        return self.stream_limits.get(stream, {"cube_core_num": -1, "vector_core_num": -1})

    def _default_set_stream_limit(
        self,
        stream: Any,
        *,
        cube_num: int = -1,
        vector_num: int = -1,
    ) -> None:
        self.calls.append(("set_stream_limit", (stream, cube_num, vector_num)))
        if cube_num < 0 and vector_num < 0:
            self.stream_limits.pop(stream, None)
        else:
            self.stream_limits[stream] = {
                "cube_core_num": cube_num,
                "vector_core_num": vector_num,
            }

    def set_stream_limit(
        self,
        stream: Any,
        *,
        cube_num: int = -1,
        vector_num: int = -1,
    ) -> None:
        if self._set_stream_limit_hook is not None:
            self._set_stream_limit_hook(
                stream, cube_num, vector_num, self._default_set_stream_limit
            )
            return
        self._default_set_stream_limit(stream, cube_num=cube_num, vector_num=vector_num)

    def _reset_stream_limit(self, stream: Any) -> None:
        self.calls.append(("reset_stream_limit", stream))
        self.stream_limits.pop(stream, None)


def _supported_capability(cube: int = 20, vector: int = 40) -> CoreLimitCapability:
    return CoreLimitCapability(
        supported=True,
        api_name="torch_npu.npu.set_stream_limit",
        device_cube_cores=cube,
        device_vector_cores=vector,
        reason=None,
    )


def test_core_budget_validation() -> None:
    budget = CoreBudget(cube_cores=8, vector_cores=16)
    assert budget.cube_cores == 8
    assert budget.vector_cores == 16

    with pytest.raises(ValueError, match="cube_cores"):
        CoreBudget(cube_cores=0, vector_cores=16)
    with pytest.raises(ValueError, match="vector_cores"):
        CoreBudget(cube_cores=8, vector_cores=-1)
    with pytest.raises(ValueError, match="cube_cores"):
        CoreBudget(cube_cores=True, vector_cores=8)

    for invalid in (1.5, 2.0, float("nan"), float("inf"), True, False):
        bad: Any = invalid
        with pytest.raises(ValueError, match="cube_cores"):
            CoreBudget(cube_cores=bad, vector_cores=8)
        with pytest.raises(ValueError, match="vector_cores"):
            CoreBudget(cube_cores=8, vector_cores=bad)


def test_validate_lane_budgets_and_overflow() -> None:
    b0 = CoreBudget(cube_cores=10, vector_cores=20)
    b1 = CoreBudget(cube_cores=10, vector_cores=20)
    validate_lane_budgets([b0, b1], device_cube_cores=20, device_vector_cores=40)

    # Reserved cores tighten available capacity.
    validate_lane_budgets(
        [CoreBudget(cube_cores=8, vector_cores=16), CoreBudget(cube_cores=8, vector_cores=16)],
        device_cube_cores=20,
        device_vector_cores=40,
        reserved_cube=4,
        reserved_vector=8,
    )

    with pytest.raises(ValueError, match="Aggregate cube core budget"):
        validate_lane_budgets(
            [
                CoreBudget(cube_cores=12, vector_cores=16),
                CoreBudget(cube_cores=10, vector_cores=16),
            ],
            device_cube_cores=20,
            device_vector_cores=40,
        )

    with pytest.raises(ValueError, match="Aggregate vector core budget"):
        validate_lane_budgets(
            [CoreBudget(cube_cores=8, vector_cores=24), CoreBudget(cube_cores=8, vector_cores=20)],
            device_cube_cores=20,
            device_vector_cores=40,
        )

    with pytest.raises(ValueError, match="reserved_cube"):
        validate_lane_budgets([], device_cube_cores=20, device_vector_cores=40, reserved_cube=20)

    for invalid in (1.5, float("nan"), float("inf"), True):
        bad: Any = invalid
        with pytest.raises(ValueError, match="device_cube_cores"):
            validate_lane_budgets([b0], device_cube_cores=bad, device_vector_cores=40)
        with pytest.raises(ValueError, match="device_vector_cores"):
            validate_lane_budgets([b0], device_cube_cores=20, device_vector_cores=bad)
        with pytest.raises(ValueError, match="reserved_cube"):
            validate_lane_budgets(
                [b0], device_cube_cores=20, device_vector_cores=40, reserved_cube=bad
            )
        with pytest.raises(ValueError, match="reserved_vector"):
            validate_lane_budgets(
                [b0], device_cube_cores=20, device_vector_cores=40, reserved_vector=bad
            )


def test_probe_core_limit_support_cpu_fallback_without_torch_npu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch_npu":
            raise ImportError("torch_npu not installed on CPU host")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    cap = probe_core_limit_support(0)
    assert cap.supported is False
    assert cap.reason is not None
    assert "torch_npu" in cap.reason


def test_probe_core_limit_support_initializes_device_before_get_limit() -> None:
    fake_npu = _FakeNpuModule(
        device_limit={"cube_core_num": 24, "vector_core_num": 48},
        require_set_device=True,
    )
    cap = probe_core_limit_support(0, npu_module=fake_npu)
    assert cap.supported is True
    assert cap.device_cube_cores == 24
    assert cap.device_vector_cores == 48
    assert fake_npu.calls[:2] == [("set_device", 0), ("get_device_limit", 0)]

    # Also supports tuple responses from get_device_limit.
    tuple_npu = _FakeNpuModule(device_limit=(20, 40), require_set_device=True)
    tuple_cap = probe_core_limit_support(1, npu_module=tuple_npu)
    assert tuple_cap.supported is True
    assert tuple_cap.device_cube_cores == 20
    assert tuple_cap.device_vector_cores == 40

    # Missing required API reports unsupported cleanly.
    incomplete_npu = _FakeNpuModule(has_reset_api=False)
    missing_cap = probe_core_limit_support(0, npu_module=incomplete_npu)
    assert missing_cap.supported is False
    assert missing_cap.reason is not None
    assert "reset_stream_limit" in missing_cap.reason

    # Non-integer device IDs and non-integer limit responses report unsupported cleanly.
    for invalid_dev in (1.5, float("nan"), True, -1):
        bad_dev_cap = probe_core_limit_support(cast(Any, invalid_dev), npu_module=fake_npu)
        assert bad_dev_cap.supported is False
        assert bad_dev_cap.reason is not None
        assert "device_id" in bad_dev_cap.reason

    for invalid_limit in (
        {"cube_core_num": 1.5, "vector_core_num": 40},
        {"cube_core_num": float("nan"), "vector_core_num": 40},
        {"cube_core_num": True, "vector_core_num": 40},
    ):
        bad_limit_npu = _FakeNpuModule(device_limit=invalid_limit)
        bad_limit_cap = probe_core_limit_support(0, npu_module=bad_limit_npu)
        assert bad_limit_cap.supported is False
        assert bad_limit_cap.reason is not None
        assert "unrecognized" in bad_limit_cap.reason


def test_probe_core_limit_support_restores_caller_device_on_success_and_failure() -> None:
    ok_npu = _FakeNpuModule(
        device_limit={"cube_core_num": 20, "vector_core_num": 40},
        require_set_device=True,
        initial_device=1,
    )
    ok_cap = probe_core_limit_support(0, npu_module=ok_npu)
    assert ok_cap.supported is True
    assert ok_npu.current_device() == 1
    assert ok_npu.calls == [("set_device", 0), ("get_device_limit", 0), ("set_device", 1)]

    failing_npu = _FakeNpuModule(
        require_set_device=True,
        initial_device=1,
        fail_get_device_limit=True,
    )
    fail_cap = probe_core_limit_support(0, npu_module=failing_npu)
    assert fail_cap.supported is False
    assert fail_cap.reason is not None
    assert "get_device_limit(0) failed" in fail_cap.reason
    assert failing_npu.current_device() == 1
    assert failing_npu.calls == [("set_device", 0), ("get_device_limit", 0), ("set_device", 1)]

    # If current_device() raises while initialized, fail fast without switching devices.
    broken_cur_npu = _FakeNpuModule(initial_device=1, fail_current_device=True)
    cur_cap = probe_core_limit_support(0, npu_module=broken_cur_npu)
    assert cur_cap.supported is False
    assert cur_cap.reason is not None
    assert "current NPU device" in cur_cap.reason
    assert broken_cur_npu.calls == []

    # If set_device(0) switches state before raising, finally restores device 1.
    def _switch_then_fail(device_id: int, default_set: Callable[[int], None]) -> None:
        default_set(device_id)
        if device_id == 0:
            raise RuntimeError("post-switch failure")

    partial_switch_npu = _FakeNpuModule(initial_device=1, set_device_hook=_switch_then_fail)
    partial_cap = probe_core_limit_support(0, npu_module=partial_switch_npu)
    assert partial_cap.supported is False
    assert partial_switch_npu.current_device() == 1

    # If restoring the previous device fails, do not report supported=True.
    def _fail_on_restore(device_id: int, default_set: Callable[[int], None]) -> None:
        if device_id == 1:
            raise RuntimeError("restore failed")
        default_set(device_id)

    restore_fail_npu = _FakeNpuModule(initial_device=1, set_device_hook=_fail_on_restore)
    restore_cap = probe_core_limit_support(0, npu_module=restore_fail_npu)
    assert restore_cap.supported is False
    assert restore_cap.reason is not None
    assert "failed to restore previous NPU device" in restore_cap.reason

    # When NPU is explicitly uninitialized, do not query current_device or restore a prior device.
    uninit_npu = _FakeNpuModule(require_set_device=True, fail_current_device=True)
    uninit_cap = probe_core_limit_support(0, npu_module=uninit_npu)
    assert uninit_cap.supported is True
    assert uninit_npu.calls == [("set_device", 0), ("get_device_limit", 0)]

    # Initialized device with current_device returning None fails fast before switching.
    none_cur_npu = _FakeNpuModule(initial_device=1)
    none_cur_npu._current_device = None
    none_cap = probe_core_limit_support(0, npu_module=none_cur_npu)
    assert none_cap.supported is False
    assert none_cap.reason is not None
    assert "returned None" in none_cap.reason
    assert none_cur_npu.calls == []

    # Silently ineffective restoration is detected via post-restore verification.
    def _noop_on_restore(device_id: int, default_set: Callable[[int], None]) -> None:
        if device_id == 0:
            default_set(device_id)

    noop_restore_npu = _FakeNpuModule(initial_device=1, set_device_hook=_noop_on_restore)
    noop_cap = probe_core_limit_support(0, npu_module=noop_restore_npu)
    assert noop_cap.supported is False
    assert noop_cap.reason is not None
    assert "failed to restore previous NPU device" in noop_cap.reason


def test_stream_core_limit_scope_apply_restore_and_exception_safety() -> None:
    stream = object()
    fake_npu = _FakeNpuModule()
    budget = CoreBudget(cube_cores=8, vector_cores=16)

    with NpuStreamCoreLimitScope(stream, budget, npu_module=fake_npu):
        assert fake_npu.stream_limits[stream] == {"cube_core_num": 8, "vector_core_num": 16}

    assert stream not in fake_npu.stream_limits
    assert ("reset_stream_limit", stream) in fake_npu.calls

    # Nested scope restores outer positive limit via set_stream_limit even on exception.
    outer = CoreBudget(cube_cores=12, vector_cores=24)
    inner = CoreBudget(cube_cores=4, vector_cores=8)
    with NpuStreamCoreLimitScope(stream, outer, npu_module=fake_npu):
        assert fake_npu.stream_limits[stream] == {"cube_core_num": 12, "vector_core_num": 24}
        with pytest.raises(RuntimeError, match="kernel failure"):
            with NpuStreamCoreLimitScope(stream, inner, npu_module=fake_npu):
                assert fake_npu.stream_limits[stream] == {
                    "cube_core_num": 4,
                    "vector_core_num": 8,
                }
                raise RuntimeError("kernel failure")
        # Outer limit must be restored after inner exception.
        assert fake_npu.stream_limits[stream] == {"cube_core_num": 12, "vector_core_num": 24}

    assert stream not in fake_npu.stream_limits

    # Partial failure inside set_stream_limit rolls back to saved prior limits.
    failed_once = False

    def _partial_set_stream_limit(
        target_stream: Any,
        cube_num: int,
        vector_num: int,
        default_set: Callable[..., None],
    ) -> None:
        nonlocal failed_once
        if not failed_once and cube_num == 8 and vector_num == 16:
            failed_once = True
            partial_npu.stream_limits[target_stream] = {
                "cube_core_num": cube_num,
                "vector_core_num": 24,
            }
            raise RuntimeError("vector limit update failed")
        default_set(target_stream, cube_num=cube_num, vector_num=vector_num)

    partial_npu = _FakeNpuModule(
        initial_stream_limits={stream: {"cube_core_num": 12, "vector_core_num": 24}},
        set_stream_limit_hook=_partial_set_stream_limit,
    )
    with pytest.raises(RuntimeError, match="vector limit update failed"):
        with NpuStreamCoreLimitScope(stream, CoreBudget(8, 16), npu_module=partial_npu):
            pass
    assert partial_npu.stream_limits[stream] == {"cube_core_num": 12, "vector_core_num": 24}

    # Re-entering the same scope instance is rejected while preserving outer restoration.
    reentry_npu = _FakeNpuModule(
        initial_stream_limits={stream: {"cube_core_num": 12, "vector_core_num": 24}}
    )
    scope = NpuStreamCoreLimitScope(stream, CoreBudget(8, 16), npu_module=reentry_npu)
    with scope:
        assert reentry_npu.stream_limits[stream] == {"cube_core_num": 8, "vector_core_num": 16}
        with pytest.raises(RuntimeError, match="not re-entrant"):
            with scope:
                pass
    assert reentry_npu.stream_limits[stream] == {"cube_core_num": 12, "vector_core_num": 24}

    # Entering without a prior limit or reset_stream_limit fails fast.
    no_reset_npu = _FakeNpuModule(has_reset_api=False)
    with pytest.raises(RuntimeError, match="reset_stream_limit is required"):
        with NpuStreamCoreLimitScope(stream, CoreBudget(8, 16), npu_module=no_reset_npu):
            pass
    assert stream not in no_reset_npu.stream_limits

    # KeyboardInterrupt during __enter__ rolls back partial writes and resets scope state.
    interrupted_once = False

    def _interrupt_set(
        target_stream: Any,
        cube_num: int,
        vector_num: int,
        default_set: Callable[..., None],
    ) -> None:
        nonlocal interrupted_once
        if not interrupted_once and cube_num == 8 and vector_num == 16:
            interrupted_once = True
            interrupt_npu.stream_limits[target_stream] = {
                "cube_core_num": cube_num,
                "vector_core_num": 24,
            }
            raise KeyboardInterrupt("interrupted")
        default_set(target_stream, cube_num=cube_num, vector_num=vector_num)

    interrupt_npu = _FakeNpuModule(
        initial_stream_limits={stream: {"cube_core_num": 12, "vector_core_num": 24}},
        set_stream_limit_hook=_interrupt_set,
    )
    interrupt_scope = NpuStreamCoreLimitScope(stream, CoreBudget(8, 16), npu_module=interrupt_npu)
    with pytest.raises(KeyboardInterrupt):
        with interrupt_scope:
            pass
    assert interrupt_npu.stream_limits[stream] == {"cube_core_num": 12, "vector_core_num": 24}
    # Scope state is clean after failed entry and can be entered subsequently.
    with interrupt_scope:
        assert interrupt_npu.stream_limits[stream] == {"cube_core_num": 8, "vector_core_num": 16}
    assert interrupt_npu.stream_limits[stream] == {"cube_core_num": 12, "vector_core_num": 24}

    # Failed rollback attaches a note to the original exception rather than discarding silently.
    def _fail_enter_and_rollback(
        target_stream: Any,
        cube_num: int,
        vector_num: int,
        default_set: Callable[..., None],
    ) -> None:
        del target_stream, default_set
        if cube_num == 8:
            raise RuntimeError("enter failure")
        raise RuntimeError("rollback failure")

    rb_fail_npu = _FakeNpuModule(
        initial_stream_limits={stream: {"cube_core_num": 12, "vector_core_num": 24}},
        set_stream_limit_hook=_fail_enter_and_rollback,
    )
    with pytest.raises(RuntimeError, match="enter failure") as exc_info:
        with NpuStreamCoreLimitScope(stream, CoreBudget(8, 16), npu_module=rb_fail_npu):
            pass
    assert any("rollback failure" in note for note in getattr(exc_info.value, "__notes__", []))

    # Re-entering the same scope from inside set_stream_limit is rejected and rolls back cleanly.
    reenter_inside_npu = _FakeNpuModule(
        initial_stream_limits={stream: {"cube_core_num": 12, "vector_core_num": 24}}
    )
    reenter_scope = NpuStreamCoreLimitScope(
        stream, CoreBudget(8, 16), npu_module=reenter_inside_npu
    )
    reentered = False

    def _reenter_during_set(
        target_stream: Any,
        cube_num: int,
        vector_num: int,
        default_set: Callable[..., None],
    ) -> None:
        nonlocal reentered
        if not reentered and cube_num == 8:
            reentered = True
            default_set(target_stream, cube_num=cube_num, vector_num=vector_num)
            with reenter_scope:
                pass
            return
        default_set(target_stream, cube_num=cube_num, vector_num=vector_num)

    reenter_inside_npu._set_stream_limit_hook = _reenter_during_set
    with pytest.raises(RuntimeError, match="not re-entrant"):
        with reenter_scope:
            pass
    assert reenter_inside_npu.stream_limits[stream] == {"cube_core_num": 12, "vector_core_num": 24}

    # Unreadable, half-set, or overlength prior stream limits fail fast without mutating.
    overlength_namedtuple = namedtuple("Limit", "cube_num vector_num extra")(-1, -1, 8)
    for bad_prior in (
        {"cube_core_num": 12, "vector_core_num": "bad"},
        {"cube_core_num": 12, "vector_core_num": -1},
        (-1, -1, 8),
        overlength_namedtuple,
    ):
        bad_prior_npu = _FakeNpuModule(initial_stream_limits={stream: bad_prior})
        with pytest.raises(RuntimeError, match="prior stream limit"):
            with NpuStreamCoreLimitScope(stream, CoreBudget(8, 16), npu_module=bad_prior_npu):
                pass
        assert bad_prior_npu.stream_limits[stream] == bad_prior
        assert all(call[0] == "get_stream_limit" for call in bad_prior_npu.calls)

    # Missing get_stream_limit fails fast instead of erasing existing stream limits.
    class _NoGetterNpu:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def is_available(self) -> bool:
            return True

        def set_stream_limit(
            self,
            target_stream: Any,
            *,
            cube_num: int = -1,
            vector_num: int = -1,
        ) -> None:
            del target_stream, cube_num, vector_num
            self.calls.append("set_stream_limit")

        def reset_stream_limit(self, target_stream: Any) -> None:
            del target_stream
            self.calls.append("reset_stream_limit")

    no_getter_npu = _NoGetterNpu()
    with pytest.raises(RuntimeError, match="get_stream_limit is missing"):
        with NpuStreamCoreLimitScope(stream, CoreBudget(8, 16), npu_module=no_getter_npu):
            pass
    assert no_getter_npu.calls == []

    # BaseException during rollback/restoration preserves the primary exception with a note.
    def _interrupt_on_rollback(
        target_stream: Any,
        cube_num: int,
        vector_num: int,
        default_set: Callable[..., None],
    ) -> None:
        del target_stream, vector_num, default_set
        if cube_num == 8:
            raise RuntimeError("primary enter error")
        raise KeyboardInterrupt("cleanup interrupt")

    kb_rb_npu = _FakeNpuModule(
        initial_stream_limits={stream: {"cube_core_num": 12, "vector_core_num": 24}},
        set_stream_limit_hook=_interrupt_on_rollback,
    )
    with pytest.raises(RuntimeError, match="primary enter error") as kb_exc:
        with NpuStreamCoreLimitScope(stream, CoreBudget(8, 16), npu_module=kb_rb_npu):
            pass
    assert any("cleanup interrupt" in note for note in getattr(kb_exc.value, "__notes__", []))

    # __exit__ restoration BaseException preserves a primary body exception with a note,
    # and propagates standalone when the scope body succeeds.
    def _interrupt_on_exit_restore(
        target_stream: Any,
        cube_num: int,
        vector_num: int,
        default_set: Callable[..., None],
    ) -> None:
        if cube_num == 12:
            raise KeyboardInterrupt("exit restore interrupt")
        default_set(target_stream, cube_num=cube_num, vector_num=vector_num)

    exit_body_npu = _FakeNpuModule(
        initial_stream_limits={stream: {"cube_core_num": 12, "vector_core_num": 24}},
        set_stream_limit_hook=_interrupt_on_exit_restore,
    )
    with pytest.raises(RuntimeError, match="primary body error") as body_exc:
        with NpuStreamCoreLimitScope(stream, CoreBudget(8, 16), npu_module=exit_body_npu):
            raise RuntimeError("primary body error")
    assert any(
        "exit restore interrupt" in note for note in getattr(body_exc.value, "__notes__", [])
    )

    exit_standalone_npu = _FakeNpuModule(
        initial_stream_limits={stream: {"cube_core_num": 12, "vector_core_num": 24}},
        set_stream_limit_hook=_interrupt_on_exit_restore,
    )
    with pytest.raises(KeyboardInterrupt, match="exit restore interrupt"):
        with NpuStreamCoreLimitScope(stream, CoreBudget(8, 16), npu_module=exit_standalone_npu):
            pass


def test_lane_execution_config_disabled_by_default_preserves_serial() -> None:
    cfg = LaneExecutionConfig()
    assert cfg.enabled is False
    # Serial default validates cleanly without probing NPU capability.
    cfg.validate(capability=None)
    cfg.validate(capability=CoreLimitCapability(supported=False, reason="no NPU"))

    # Even multi-TP/graph flags do not break validation when disabled.
    disabled_custom = LaneExecutionConfig(enabled=False, tp_size=4, allow_graph_replay=True)
    disabled_custom.validate(capability=None)

    dispatcher = BoundedLaneDispatcher(cfg)
    assert dispatcher.lanes == ()
    assert dispatcher.is_drained() is True
    with pytest.raises(RuntimeError, match="disabled"):
        dispatcher.submit_or_admit("batch-0")


def test_lane_execution_config_fail_fast_checks() -> None:
    cap = _supported_capability(20, 40)
    budgets = (CoreBudget(8, 16), CoreBudget(8, 16))

    with pytest.raises(ValueError, match="tp_size == 1"):
        LaneExecutionConfig(enabled=True, tp_size=2, lane_budgets=budgets).validate(cap)
    with pytest.raises(ValueError, match="tp_size == 1"):
        LaneExecutionConfig(enabled=True, tp_size=cast(Any, True), lane_budgets=budgets).validate(
            cap
        )
    with pytest.raises(ValueError, match="num_lanes"):
        LaneExecutionConfig(enabled=True, num_lanes=cast(Any, 1.5), lane_budgets=budgets).validate(
            cap
        )
    with pytest.raises(ValueError, match="max_pending_requests"):
        LaneExecutionConfig(
            enabled=True,
            max_pending_requests=cast(Any, float("nan")),
            lane_budgets=budgets,
        ).validate(cap)

    with pytest.raises(ValueError, match="allow_graph_replay"):
        LaneExecutionConfig(enabled=True, allow_graph_replay=True, lane_budgets=budgets).validate(
            cap
        )

    with pytest.raises(ValueError, match="num_lanes"):
        LaneExecutionConfig(enabled=True, num_lanes=0, lane_budgets=()).validate(cap)

    with pytest.raises(ValueError, match="lane_budgets length"):
        LaneExecutionConfig(enabled=True, num_lanes=2, lane_budgets=(CoreBudget(8, 16),)).validate(
            cap
        )

    with pytest.raises(ValueError, match="unsupported"):
        LaneExecutionConfig(enabled=True, lane_budgets=budgets).validate(
            CoreLimitCapability(supported=False, reason="missing API")
        )

    with pytest.raises(ValueError, match="Aggregate cube core budget"):
        LaneExecutionConfig(
            enabled=True,
            num_lanes=2,
            lane_budgets=(CoreBudget(12, 16), CoreBudget(12, 16)),
        ).validate(cap)


def test_bounded_fcfs_and_backpressure() -> None:
    cap = _supported_capability(20, 40)
    cfg = LaneExecutionConfig(
        enabled=True,
        num_lanes=2,
        max_pending_requests=2,
        lane_budgets=(CoreBudget(10, 20), CoreBudget(10, 20)),
    )
    dispatcher = BoundedLaneDispatcher(cfg, cap, streams=("s0", "s1"))

    lease0 = dispatcher.submit_or_admit("req-0")
    lease1 = dispatcher.submit_or_admit("req-1")
    assert lease0 is not None and lease0.lane_id == 0
    assert lease1 is not None and lease1.lane_id == 1

    # Next two requests queue in bounded FCFS order.
    assert dispatcher.submit_or_admit("req-2") is None
    assert dispatcher.submit_or_admit("req-3") is None
    assert dispatcher.pending_count == 2

    # Fifth request hits explicit backpressure instead of dropping silently.
    with pytest.raises(RuntimeError, match="full"):
        dispatcher.submit_or_admit("req-4")
    assert dispatcher.pending_count == 2

    # Completing lane 0 allows FCFS dispatch of req-2 before req-3.
    dispatcher.mark_running(lease0)
    dispatcher.complete(lease0)
    lease2 = dispatcher.dispatch_next()
    assert lease2 is not None
    assert lease2.batch_id == "req-2"
    assert lease2.lane_id == 0
    assert lease2.generation > lease0.generation

    dispatcher.mark_running(lease1)
    dispatcher.complete(lease1)
    lease3 = dispatcher.dispatch_next()
    assert lease3 is not None
    assert lease3.batch_id == "req-3"
    assert lease3.lane_id == 1
    assert dispatcher.pending_count == 0


def test_stale_generation_rejection_and_lane_isolation() -> None:
    cap = _supported_capability(20, 40)
    cfg = LaneExecutionConfig(
        enabled=True,
        num_lanes=2,
        max_pending_requests=4,
        lane_budgets=(CoreBudget(8, 16), CoreBudget(12, 24)),
    )
    dispatcher = BoundedLaneDispatcher(cfg, cap, streams=("stream-a", "stream-b"))

    lease_old = dispatcher.submit_or_admit("req-a")
    lease_other = dispatcher.submit_or_admit("req-b")
    assert lease_old is not None and lease_other is not None

    lane0 = dispatcher.get_lane(0)
    lane1 = dispatcher.get_lane(1)
    lane0.staging_buffers["input_ids"] = [1, 2, 3]
    lane1.staging_buffers["input_ids"] = [9, 8]
    assert lane0.staging_buffers != lane1.staging_buffers

    dispatcher.mark_running(lease_old)
    dispatcher.complete(lease_old)
    assert lane0.staging_buffers == {}
    assert lane1.staging_buffers == {"input_ids": [9, 8]}

    lease_new = dispatcher.submit_or_admit("req-c")
    assert lease_new is not None and lease_new.lane_id == 0
    assert lease_new.generation > lease_old.generation

    # Delayed stale operations with lease_old must fail and leave lease_new intact.
    for action in (dispatcher.mark_running, dispatcher.complete, dispatcher.cancel):
        with pytest.raises(ValueError, match="Stale or unknown lease"):
            action(lease_old)
    with pytest.raises(ValueError, match="Stale or unknown lease"):
        dispatcher.finalize_cancelled(LaneLease(0, "req-c", lease_old.generation, lease_new.budget))

    assert lane0.active_lease == lease_new
    assert lane0.state == LaneState.ADMITTED


def test_leases_are_fenced_across_rebuilt_dispatcher_instances() -> None:
    cap = _supported_capability(20, 40)
    cfg = LaneExecutionConfig(
        enabled=True,
        num_lanes=2,
        max_pending_requests=4,
        lane_budgets=(CoreBudget(8, 16), CoreBudget(12, 24)),
    )
    dispatcher_old = BoundedLaneDispatcher(cfg, cap, streams=("old-0", "old-1"))
    dispatcher_new = BoundedLaneDispatcher(cfg, cap, streams=("new-0", "new-1"))

    lease_old = dispatcher_old.submit_or_admit("req-0")
    lease_new = dispatcher_new.submit_or_admit("req-0")
    assert lease_old is not None and lease_new is not None
    assert lease_old.lane_id == lease_new.lane_id == 0
    assert lease_old.batch_id == lease_new.batch_id == "req-0"
    assert lease_old.generation == lease_new.generation == 1
    assert lease_old.budget == lease_new.budget
    assert lease_old.dispatcher_token != lease_new.dispatcher_token
    assert lease_old != lease_new
    assert lease_old is not lease_new

    lane_new = dispatcher_new.get_lane(0)
    lane_new.staging_buffers["input_ids"] = [42, 43]
    for action in (
        dispatcher_new.mark_running,
        dispatcher_new.complete,
        dispatcher_new.cancel,
        dispatcher_new.finalize_cancelled,
    ):
        with pytest.raises(ValueError, match="Stale or unknown lease"):
            action(lease_old)

    # A reconstructed copy with matching fields is also rejected by identity fencing.
    forged_lease = LaneLease(
        lane_id=lease_new.lane_id,
        batch_id=lease_new.batch_id,
        generation=lease_new.generation,
        budget=lease_new.budget,
        dispatcher_token=lease_new.dispatcher_token,
    )
    with pytest.raises(ValueError, match="Stale or unknown lease"):
        dispatcher_new.complete(forged_lease)

    assert lane_new.active_lease is lease_new
    assert lane_new.state == LaneState.ADMITTED
    assert lane_new.staging_buffers == {"input_ids": [42, 43]}


def test_cancellation_retains_buffers_until_device_completion() -> None:
    cap = _supported_capability(20, 40)
    cfg = LaneExecutionConfig(
        enabled=True,
        num_lanes=1,
        max_pending_requests=4,
        lane_budgets=(CoreBudget(10, 20),),
    )
    dispatcher = BoundedLaneDispatcher(cfg, cap, streams=("stream-0",))
    lease = dispatcher.submit_or_admit("req-cancel")
    assert lease is not None
    lane = dispatcher.mark_running(lease)

    lane.staging_buffers["hidden"] = "tensor-ref"
    lane.kv_metadata = {"seq_len": 16}
    lane.completion_event = "npu-event-1"

    dispatcher.cancel(lease)
    assert lane.state == LaneState.CANCELLING
    assert lane.cancel_requested is True
    # Buffers and metadata stay alive until device completion is finalized.
    assert lane.staging_buffers == {"hidden": "tensor-ref"}
    assert lane.kv_metadata == {"seq_len": 16}
    assert lane.completion_event == "npu-event-1"
    assert lane.active_lease == lease

    with pytest.raises(ValueError, match="finalize_cancelled"):
        dispatcher.complete(lease)

    dispatcher.finalize_cancelled(lease)
    lane = dispatcher.get_lane(0)
    assert lane.state == LaneState.IDLE
    assert lane.active_lease is None
    assert lane.cancel_requested is False
    assert lane.staging_buffers == {}
    assert lane.kv_metadata is None
    assert lane.completion_event is None


def test_cancel_pending_releases_queue_capacity_and_unblocks_drain() -> None:
    cap = _supported_capability(20, 40)
    cfg = LaneExecutionConfig(
        enabled=True,
        num_lanes=1,
        max_pending_requests=1,
        lane_budgets=(CoreBudget(10, 20),),
    )
    dispatcher = BoundedLaneDispatcher(cfg, cap, streams=("stream-0",))

    active_lease = dispatcher.submit_or_admit("req-active")
    assert active_lease is not None
    assert dispatcher.submit_or_admit("req-queued") is None
    assert dispatcher.pending_count == 1

    # Queue is full until the queued request is cancelled.
    with pytest.raises(RuntimeError, match="full"):
        dispatcher.submit_or_admit("req-replacement")

    assert dispatcher.cancel_pending("req-queued") is True
    assert dispatcher.cancel_pending("req-queued") is False
    assert dispatcher.pending_count == 0

    # Capacity is immediately reusable, and cancelling the last queued item unblocks drain.
    assert dispatcher.submit_or_admit("req-replacement") is None
    dispatcher.begin_drain()
    dispatcher.complete(active_lease)
    assert dispatcher.is_drained() is False
    assert dispatcher.cancel_pending("req-replacement") is True
    assert dispatcher.is_drained() is True
    assert dispatcher.get_lane(0).state == LaneState.DRAINING


def test_drain_barrier_for_weight_updates() -> None:
    cap = _supported_capability(20, 40)
    cfg = LaneExecutionConfig(
        enabled=True,
        num_lanes=2,
        max_pending_requests=4,
        lane_budgets=(CoreBudget(8, 16), CoreBudget(8, 16)),
    )
    dispatcher = BoundedLaneDispatcher(cfg, cap)

    lease0 = dispatcher.submit_or_admit("req-0")
    assert lease0 is not None
    dispatcher.mark_running(lease0)

    dispatcher.begin_drain()
    assert dispatcher.is_draining is True
    assert dispatcher.get_lane(1).state == LaneState.DRAINING
    assert dispatcher.is_drained() is False

    with pytest.raises(RuntimeError, match="draining"):
        dispatcher.submit_or_admit("req-new")

    with pytest.raises(RuntimeError, match="Cannot end drain"):
        dispatcher.end_drain()

    dispatcher.complete(lease0)
    assert dispatcher.get_lane(0).state == LaneState.DRAINING
    assert dispatcher.is_drained() is True

    dispatcher.end_drain()
    assert dispatcher.is_draining is False
    assert dispatcher.get_lane(0).state == LaneState.IDLE
    assert dispatcher.get_lane(1).state == LaneState.IDLE
