# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Select GR scheduling around the pinned MLU async scheduler."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_mlu.v1.core.sched.async_scheduler import AsyncScheduler

from vllm_gr.v1.core.sched.scheduler_patch import wrap_gr_schedule

if TYPE_CHECKING:
    from collections import deque
    from typing import Any

    from vllm.config import VllmConfig


class MLUGRAsyncScheduler(AsyncScheduler):
    """Keep the vendor scheduling pass and add GR admission and output metadata."""

    schedule = wrap_gr_schedule(AsyncScheduler.schedule)
    supports_gr_native_interleave = True

    @staticmethod
    def validate_gr_batch_queue(batch_queue: deque[Any] | None, batch_queue_size: int) -> None:
        capacity = batch_queue.maxlen if batch_queue is not None else None
        if capacity is None or capacity < 2 or batch_queue_size < 2:
            raise RuntimeError(
                "MLU GR Beam requires an EngineCore batch queue with at least two slots"
            )


def configure_gr_scheduler(config: VllmConfig) -> None:
    """Install the scheduler only for the validated MLU Beam profile."""
    scheduler = config.scheduler_config
    scheduler_cls = scheduler.get_scheduler_cls()
    if scheduler_cls is MLUGRAsyncScheduler:
        return
    if scheduler_cls is not AsyncScheduler:
        raise ValueError("MLU GR Beam requires the vendor AsyncScheduler")
    scheduler.scheduler_cls = "vllm_gr.v1.core.sched.mlu_scheduler.MLUGRAsyncScheduler"
