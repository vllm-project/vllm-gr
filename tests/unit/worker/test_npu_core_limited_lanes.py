# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU unit tests for Ascend NPU core-limited execution lanes (Phase 1)."""

from __future__ import annotations

import builtins
from typing import Any

import pytest

from vllm_gr.v1.worker.npu.core_limit import (
    CoreBudget,
    CoreLimitCapability,
    NpuStreamCoreLimitScope,
    probe_core_limit_support,
    validate_lane_budgets,
)
from vllm_gr.v1.worker.npu.execution_lanes import (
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
        self.calls: list[tuple[str, Any]] = []
        if has_reset_api:
            self.reset_stream_limit = self._reset_stream_limit

    def is_available(self) -> bool:
        return self.available

    def set_device(self, device_id: int) -> None:
        self.calls.append(("set_device", device_id))
        self.initialized_devices.add(device_id)

    def get_device_limit(self, device_id: int) -> Any:
        self.calls.append(("get_device_limit", device_id))
        if self.require_set_device and device_id not in self.initialized_devices:
            raise RuntimeError(f"NPU device {device_id} has not been initialized!")
        return self.device_limit

    def get_stream_limit(self, stream: Any) -> Any:
        self.calls.append(("get_stream_limit", stream))
        return self.stream_limits.get(stream, {"cube_core_num": -1, "vector_core_num": -1})

    def set_stream_limit(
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
    assert lane.state == LaneState.IDLE
    assert lane.active_lease is None
    assert lane.cancel_requested is False
    assert lane.staging_buffers == {}
    assert lane.kv_metadata is None
    assert lane.completion_event is None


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
