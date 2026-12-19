# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Verify scheduler selection and BatchQueue capacity on the vendor stack."""

from collections import deque
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import pytest

pytestmark = [pytest.mark.mlu_test, pytest.mark.l1]


@skipUnless(find_spec("vllm_mlu") is not None, "requires the Cambricon vLLM runtime")
class TestMLUScheduler(TestCase):
    def test_beam_wrapper_preserves_the_vendor_schedule(self) -> None:
        from vllm_mlu.v1.core.sched.async_scheduler import AsyncScheduler

        from vllm_gr.platforms.mlu.platform import MLUGRPlatform
        from vllm_gr.v1.core.sched.gr_scheduler import GRSchedulerMixin
        from vllm_gr.v1.core.sched.mlu_scheduler import MLUGRAsyncScheduler

        vendor_schedule = AsyncScheduler.schedule
        platform = MLUGRPlatform()

        self.assertIs(platform.get_gr_scheduler_cls(AsyncScheduler), MLUGRAsyncScheduler)
        self.assertIs(platform.get_gr_scheduler_cls(MLUGRAsyncScheduler), MLUGRAsyncScheduler)
        self.assertIs(MLUGRAsyncScheduler.schedule, GRSchedulerMixin.schedule)
        self.assertIs(
            getattr(super(GRSchedulerMixin, MLUGRAsyncScheduler), "schedule"), vendor_schedule
        )
        self.assertIs(AsyncScheduler.schedule, vendor_schedule)

        custom_scheduler = type("UnqualifiedScheduler", (AsyncScheduler,), {})
        self.assertIsNone(platform.get_gr_scheduler_cls(custom_scheduler))

    def test_beam_checks_the_live_batch_queue_capacity(self) -> None:
        from vllm_gr.v1.engine.core import validate_gr_batch_queue

        validate_gr_batch_queue(SimpleNamespace(batch_queue=deque(maxlen=2), batch_queue_size=2))
        validate_gr_batch_queue(SimpleNamespace(batch_queue=deque(), batch_queue_size=2))
        invalid_queues: tuple[tuple[deque[object] | None, int, str], ...] = (
            (None, 2, "batch queue with at least two slots"),
            (deque(maxlen=2), 1, "batch queue with at least two slots"),
            (deque(maxlen=1), 2, "capacity 1 is smaller than batch_queue_size 2"),
            (deque(maxlen=2), 3, "capacity 2 is smaller than batch_queue_size 3"),
        )
        for queue, declared_size, message in invalid_queues:
            with (
                self.subTest(queue=queue, declared_size=declared_size),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                validate_gr_batch_queue(
                    SimpleNamespace(batch_queue=queue, batch_queue_size=declared_size)
                )
