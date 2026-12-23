# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-call"

"""Exercise physical step accounting on an engine-local Beam scheduler."""

from __future__ import annotations

from contextlib import nullcontext
from copy import copy
from types import SimpleNamespace
from typing import Any

import pytest

from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR
from vllm_gr.v1.core.sched import beam_async_scheduler as sessions
from vllm_gr.v1.core.sched.beam_session import GRSessionStatus
from vllm_gr.v1.core.sched.gr_scheduler import GRSchedulerMixin
from vllm_gr.v1.distributed.kv_transfer.user_store.scheduler import (
    UserStoreDiscardPlan,
    UserStoreMetadata,
    UserStoreScheduler,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture
def scheduler(monkeypatch: pytest.MonkeyPatch) -> Any:
    class NativeScheduler:
        def __init__(self) -> None:
            self.defer_block_free = True
            self.sched_step_seq = 0
            self.processed_step_seq = 0
            self.deferred = [(1, 7), (2, 8)]
            self.freed: list[int] = []
            self.loads: list[int] = []
            self.native_updates: list[int] = []
            self.retirement_frames: list[SimpleNamespace] = []
            self.transfer_only = False
            self.request_id: str | None = "beam"
            self.requests = {
                request_id: SimpleNamespace(num_in_flight_tokens=0)
                for request_id in ("beam", "ordinary")
            }
            store = UserStoreScheduler()
            self.connector = SimpleNamespace(user_store_scheduler=store)
            self.kv_cache_manager = SimpleNamespace(
                coordinator=SimpleNamespace(cache_blocks=lambda *args: None)
            )
            self._gr_v1_request_sessions = {"beam": "beam"}
            self._gr_v1_sessions = {
                "beam": SimpleNamespace(
                    session_id="beam",
                    owner_generation=1,
                    request_ids=("beam",),
                    _in_flight_dispatches=set(),
                    status=GRSessionStatus.RUNNING,
                ),
            }

        def _drain_deferred_frees(self) -> None:
            while self.deferred and self.deferred[0][0] <= self.processed_step_seq:
                self.freed.append(self.deferred.pop(0)[1])

        def _drain_deferred_loads(self) -> None:
            self.loads.append(self.processed_step_seq)

        def schedule(self, throttle_prefills: bool = False) -> SimpleNamespace:
            counts = {self.request_id: 1} if self.request_id is not None else {}
            self.sched_step_seq += bool(counts)
            for request_id, num_tokens in counts.items():
                self.requests[request_id].num_in_flight_tokens += num_tokens
            return SimpleNamespace(
                total_num_scheduled_tokens=len(counts),
                num_scheduled_tokens=counts,
                kv_connector_metadata=UserStoreMetadata(
                    discards=(UserStoreDiscardPlan("g", "op", 1),) if self.transfer_only else ()
                ),
            )

        def update_from_output(
            self, output: SimpleNamespace, result: object
        ) -> dict[int, SimpleNamespace]:
            count = output.total_num_scheduled_tokens
            self.native_updates.append(count)
            if count:
                self.processed_step_seq += 1
                self._drain_deferred_frees()
                self._drain_deferred_loads()
            for request_id, num_tokens in output.num_scheduled_tokens.items():
                self.requests[request_id].num_in_flight_tokens -= num_tokens
            return {}

    class Scheduler(GRSchedulerMixin, NativeScheduler):
        def attach_gr_stage_metadata(self, output: object, session: SimpleNamespace) -> object:
            session._in_flight_dispatches.add(self.sched_step_seq)
            return SimpleNamespace(owner_generation=1, dispatch_id=self.sched_step_seq)

        def update_gr_from_output(
            self, session: SimpleNamespace, output: SimpleNamespace, result: SimpleNamespace
        ) -> SimpleNamespace:
            session._in_flight_dispatches.remove(
                getattr(output, GR_STAGE_OUTPUT_ATTR)["beam"].dispatch_id
            )
            return SimpleNamespace(error=result.error)

    monkeypatch.setattr(sessions, "gr_admission", lambda _: nullcontext())
    monkeypatch.setattr(
        sessions, "attach_gr_retirement", lambda s, output: s.retirement_frames.append(output)
    )
    return Scheduler()


def test_malformed_beam_result_releases_pages_before_zero_token_retirement(scheduler: Any) -> None:
    output = scheduler.schedule()
    scheduler.update_from_output(output, SimpleNamespace(error="missing worker result"))
    assert scheduler.processed_step_seq == 1
    assert scheduler.freed == [7]
    assert scheduler.loads == [1]
    assert scheduler.requests["beam"].num_in_flight_tokens == 0
    assert not scheduler.native_updates

    scheduler.request_id = None
    scheduler.update_from_output(scheduler.schedule(), SimpleNamespace())
    assert scheduler.processed_step_seq == 1
    assert scheduler.freed == [7]
    assert scheduler.loads == [1]
    assert scheduler.native_updates == [0]


def test_transfer_only_output_preserves_connector_dispatch_before_retirement(
    scheduler: Any,
) -> None:
    scheduler.request_id = None
    scheduler.transfer_only = True
    transfer = scheduler.schedule()
    assert transfer.total_num_scheduled_tokens == 0
    assert not scheduler.retirement_frames
    scheduler.update_from_output(transfer, SimpleNamespace())
    assert scheduler.native_updates == [0]
    assert scheduler.processed_step_seq == 0

    scheduler.transfer_only = False
    next_step = scheduler.schedule()
    assert scheduler.retirement_frames == [next_step]
    assert not scheduler.freed
    assert not scheduler.loads


def test_late_beam_frame_settles_once_without_accepting_unissued_copy(scheduler: Any) -> None:
    output = scheduler.schedule()
    scheduler._gr_v1_sessions.clear()
    scheduler.request_id = "ordinary"
    ordinary = scheduler.schedule()

    scheduler.update_from_output(copy(output), SimpleNamespace())
    assert scheduler.processed_step_seq == 0
    assert not scheduler.freed
    scheduler.update_from_output(output, SimpleNamespace())
    scheduler.update_from_output(output, SimpleNamespace())
    assert scheduler.processed_step_seq == 1
    assert scheduler.freed == [7]
    assert scheduler.loads == [1]
    assert not scheduler.native_updates

    scheduler.update_from_output(ordinary, SimpleNamespace())
    assert scheduler.processed_step_seq == 2
    assert scheduler.freed == [7, 8]
    assert scheduler.loads == [1, 2]
    assert scheduler.native_updates == [1]


def test_native_update_owns_valid_beam_fence_and_preserves_fifo(scheduler: Any) -> None:
    first = scheduler.schedule()
    second = scheduler.schedule()
    with pytest.raises(RuntimeError, match="Out-of-order GR deferred KV release fence"):
        scheduler.update_from_output(second, SimpleNamespace(error=None))
    assert scheduler.processed_step_seq == 0
    assert not scheduler.freed

    scheduler.update_from_output(first, SimpleNamespace(error=None))
    scheduler.update_from_output(first, SimpleNamespace(error=None))
    assert scheduler.freed == [7]
    assert scheduler.native_updates == [1]
    scheduler.update_from_output(second, SimpleNamespace(error=None))
    assert scheduler.freed == [7, 8]
    assert scheduler.native_updates == [1, 1]
    assert not scheduler._gr_store_steps


def test_disabled_connector_leaves_beam_update_to_native_scheduler(scheduler: Any) -> None:
    scheduler.connector = None
    output = scheduler.schedule()
    scheduler.update_from_output(output, SimpleNamespace(error=None))
    assert scheduler.native_updates == [1]
    assert scheduler.freed == [7]
    assert scheduler._gr_store_steps is None
