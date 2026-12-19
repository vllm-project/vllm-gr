# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bounded execution lanes and ownership state for core-limited NPU inference.

Phase 1 provides opt-in, hardware-free lane state and dispatch primitives:
disabled by default with zero impact on existing serial NPU/CUDA execution.
"""

from __future__ import annotations

import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from vllm_gr.v1.worker.npu.core_limit import (
    CoreBudget,
    CoreLimitCapability,
    validate_lane_budgets,
)


class LaneState(str, Enum):
    """Lifecycle states of an isolated NPU execution lane."""

    IDLE = "idle"
    ADMITTED = "admitted"
    RUNNING = "running"
    CANCELLING = "cancelling"
    DRAINING = "draining"


@dataclass(frozen=True)
class LaneExecutionConfig:
    """Configuration for opt-in core-limited NPU execution lanes."""

    enabled: bool = False
    num_lanes: int = 2
    max_pending_requests: int = 16
    lane_budgets: tuple[CoreBudget, ...] = ()
    tp_size: int = 1
    allow_graph_replay: bool = False

    def validate(self, capability: CoreLimitCapability | None = None) -> None:
        """Fail fast on unsupported Phase 1 lane configurations."""
        if not self.enabled:
            return
        if isinstance(self.tp_size, bool) or not isinstance(self.tp_size, int) or self.tp_size != 1:
            raise ValueError(
                f"Core-limited NPU lanes require tp_size == 1 in Phase 1, got {self.tp_size!r}"
            )
        if (
            isinstance(self.num_lanes, bool)
            or not isinstance(self.num_lanes, int)
            or self.num_lanes < 1
        ):
            raise ValueError(f"num_lanes must be an integer >= 1, got {self.num_lanes!r}")
        if (
            isinstance(self.max_pending_requests, bool)
            or not isinstance(self.max_pending_requests, int)
            or self.max_pending_requests < 1
        ):
            raise ValueError(
                f"max_pending_requests must be an integer >= 1, got {self.max_pending_requests!r}"
            )
        if self.allow_graph_replay:
            raise ValueError(
                "allow_graph_replay=True is unsupported until Phase 2 graph qualification"
            )
        if len(self.lane_budgets) != self.num_lanes:
            raise ValueError(
                f"lane_budgets length ({len(self.lane_budgets)}) must match "
                f"num_lanes ({self.num_lanes})"
            )
        for idx, budget in enumerate(self.lane_budgets):
            if not isinstance(budget, CoreBudget):
                raise TypeError(
                    f"lane_budgets[{idx}] must be a CoreBudget, got {type(budget).__name__}"
                )

        if capability is None or not capability.supported:
            reason = capability.reason if capability is not None else "capability not probed"
            raise ValueError(f"NPU core-limit capability is unsupported: {reason}")
        if capability.device_cube_cores is None or capability.device_vector_cores is None:
            raise ValueError("NPU core-limit capability is missing device core counts")

        validate_lane_budgets(
            self.lane_budgets,
            capability.device_cube_cores,
            capability.device_vector_cores,
        )


@dataclass(frozen=True)
class LaneLease:
    """Generation- and dispatcher-fenced ownership token binding a batch to a lane."""

    lane_id: int
    batch_id: str
    generation: int
    budget: CoreBudget
    dispatcher_token: str = ""


@dataclass
class LaneExecutionState:
    """Isolated per-lane mutable state holder replacing shared runner globals."""

    lane_id: int
    budget: CoreBudget | None = None
    state: LaneState = LaneState.IDLE
    active_lease: LaneLease | None = None
    stream: Any = None
    staging_buffers: dict[str, Any] = field(default_factory=dict)
    kv_metadata: Any = None
    completion_event: Any = None
    cancel_requested: bool = False

    def clear_transient_state(self) -> None:
        """Release transient per-batch buffers only after device work completes."""
        self.staging_buffers.clear()
        self.kv_metadata = None
        self.completion_event = None
        self.active_lease = None
        self.cancel_requested = False


class BoundedLaneDispatcher:
    """Bounded FCFS lane admission, generation fencing, cancel, and drain barrier."""

    def __init__(
        self,
        config: LaneExecutionConfig,
        capability: CoreLimitCapability | None = None,
        *,
        streams: Sequence[Any] | None = None,
    ) -> None:
        config.validate(capability)
        self.config = config
        self._dispatcher_token = uuid.uuid4().hex
        self._pending: deque[str] = deque()
        self._generation = 0
        self._draining = False

        if not config.enabled:
            self._lanes: tuple[LaneExecutionState, ...] = ()
            return

        if streams is not None and len(streams) != config.num_lanes:
            raise ValueError(
                f"streams length ({len(streams)}) must match num_lanes ({config.num_lanes})"
            )

        self._lanes = tuple(
            LaneExecutionState(
                lane_id=lane_id,
                budget=config.lane_budgets[lane_id],
                stream=streams[lane_id] if streams is not None else None,
            )
            for lane_id in range(config.num_lanes)
        )

    @property
    def lanes(self) -> tuple[LaneExecutionState, ...]:
        """Return isolated per-lane state objects."""
        return self._lanes

    @property
    def pending_count(self) -> int:
        """Return the number of queued batches waiting for an idle lane."""
        return len(self._pending)

    @property
    def is_draining(self) -> bool:
        """Return whether new admissions are blocked for draining."""
        return self._draining

    def get_lane(self, lane_id: int) -> LaneExecutionState:
        """Return the state holder for ``lane_id``."""
        if (
            isinstance(lane_id, bool)
            or not isinstance(lane_id, int)
            or lane_id < 0
            or lane_id >= len(self._lanes)
        ):
            raise ValueError(f"invalid lane_id: {lane_id!r}")
        return self._lanes[lane_id]

    def submit_or_admit(self, batch_id: str) -> LaneLease | None:
        """Admit ``batch_id`` to an idle lane or enqueue in bounded FCFS order."""
        if not self.config.enabled:
            raise RuntimeError("BoundedLaneDispatcher is disabled")
        if not batch_id:
            raise ValueError("batch_id must be a non-empty string")
        if self._draining:
            raise RuntimeError("Lane dispatcher is draining; new admissions are rejected")
        if self._is_batch_known(batch_id):
            raise ValueError(f"batch_id {batch_id!r} is already pending or active")

        if not self._pending:
            idle_lane = self._find_idle_lane()
            if idle_lane is not None:
                return self._allocate_lease(idle_lane, batch_id)

        if len(self._pending) >= self.config.max_pending_requests:
            raise RuntimeError(
                f"Lane pending queue full ({len(self._pending)}/"
                f"{self.config.max_pending_requests}); rejecting {batch_id!r}"
            )
        self._pending.append(batch_id)
        return None

    def dispatch_next(self) -> LaneLease | None:
        """Allocate the oldest pending batch onto the next idle lane, if any."""
        if not self.config.enabled or not self._pending:
            return None
        idle_lane = self._find_idle_lane()
        if idle_lane is None:
            return None
        batch_id = self._pending.popleft()
        return self._allocate_lease(idle_lane, batch_id)

    def mark_running(self, lease: LaneLease) -> LaneExecutionState:
        """Transition an admitted lane into ``RUNNING`` after validating its lease."""
        lane = self._validate_active_lease(lease)
        if lane.state != LaneState.ADMITTED:
            raise ValueError(
                f"Lane {lane.lane_id} must be ADMITTED before RUNNING, got {lane.state.value}"
            )
        lane.state = LaneState.RUNNING
        return lane

    def complete(self, lease: LaneLease) -> None:
        """Complete an active batch and return its lane to ``IDLE`` (or ``DRAINING``)."""
        lane = self._validate_active_lease(lease)
        if lane.state not in (LaneState.ADMITTED, LaneState.RUNNING):
            raise ValueError(
                f"Lane {lane.lane_id} in state {lane.state.value} cannot complete normally; "
                "use finalize_cancelled for CANCELLING lanes"
            )
        lane.clear_transient_state()
        lane.state = self._settled_state()

    def cancel_pending(self, batch_id: str) -> bool:
        """Withdraw a queued (not yet admitted) ``batch_id`` from the pending queue.

        Returns ``True`` if ``batch_id`` was removed, or ``False`` if it was not pending.
        Active batches must be cancelled via :meth:`cancel` with their ``LaneLease``.
        """
        if not batch_id:
            raise ValueError("batch_id must be a non-empty string")
        try:
            self._pending.remove(batch_id)
        except ValueError:
            return False
        if self._draining and not self._pending:
            for lane in self._lanes:
                if lane.state == LaneState.IDLE:
                    lane.state = LaneState.DRAINING
        return True

    def cancel(self, lease: LaneLease) -> LaneExecutionState:
        """Mark an active lane ``CANCELLING`` while retaining buffers until device completion."""
        lane = self._validate_active_lease(lease)
        if lane.state == LaneState.CANCELLING:
            return lane
        if lane.state not in (LaneState.ADMITTED, LaneState.RUNNING):
            raise ValueError(f"Lane {lane.lane_id} in state {lane.state.value} cannot cancel")
        lane.state = LaneState.CANCELLING
        lane.cancel_requested = True
        return lane

    def finalize_cancelled(self, lease: LaneLease) -> None:
        """Clear retained lane buffers after device completion of a cancelled batch."""
        lane = self._validate_active_lease(lease)
        if lane.state != LaneState.CANCELLING:
            raise ValueError(
                f"Lane {lane.lane_id} must be CANCELLING to finalize, got {lane.state.value}"
            )
        lane.clear_transient_state()
        lane.state = self._settled_state()

    def begin_drain(self) -> None:
        """Block new admissions and transition idle lanes into ``DRAINING``."""
        self._draining = True
        if not self._pending:
            for lane in self._lanes:
                if lane.state == LaneState.IDLE:
                    lane.state = LaneState.DRAINING

    def is_drained(self) -> bool:
        """Return ``True`` when pending work and all active/cancelling lanes have settled."""
        if self._pending:
            return False
        return all(
            lane.state in (LaneState.IDLE, LaneState.DRAINING) and lane.active_lease is None
            for lane in self._lanes
        )

    def end_drain(self) -> None:
        """Re-enable admissions once draining has completed."""
        if not self.is_drained():
            raise RuntimeError("Cannot end drain while lanes or pending batches remain active")
        self._draining = False
        for lane in self._lanes:
            if lane.state == LaneState.DRAINING:
                lane.state = LaneState.IDLE

    def _find_idle_lane(self) -> LaneExecutionState | None:
        for lane in self._lanes:
            if lane.state == LaneState.IDLE:
                return lane
        return None

    def _is_batch_known(self, batch_id: str) -> bool:
        if batch_id in self._pending:
            return True
        return any(
            lane.active_lease is not None and lane.active_lease.batch_id == batch_id
            for lane in self._lanes
        )

    def _allocate_lease(self, lane: LaneExecutionState, batch_id: str) -> LaneLease:
        if lane.budget is None:
            raise RuntimeError(f"Lane {lane.lane_id} is missing a CoreBudget")
        self._generation += 1
        lease = LaneLease(
            lane_id=lane.lane_id,
            batch_id=batch_id,
            generation=self._generation,
            budget=lane.budget,
            dispatcher_token=self._dispatcher_token,
        )
        lane.state = LaneState.ADMITTED
        lane.active_lease = lease
        lane.cancel_requested = False
        return lease

    def _validate_active_lease(self, lease: LaneLease) -> LaneExecutionState:
        if not isinstance(lease, LaneLease):
            raise ValueError(f"Stale or unknown lease {lease!r}")
        lane = self.get_lane(lease.lane_id)
        if (
            lane.active_lease is None
            or lease.dispatcher_token != self._dispatcher_token
            or lane.active_lease is not lease
        ):
            raise ValueError(
                f"Stale or unknown lease {lease!r} for lane {lease.lane_id} "
                f"(active={lane.active_lease!r})"
            )
        return lane

    def _settled_state(self) -> LaneState:
        if self._draining and not self._pending:
            return LaneState.DRAINING
        return LaneState.IDLE
