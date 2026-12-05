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

        from vllm_gr.v1.core.sched.mlu_scheduler import MLUGRAsyncScheduler, configure_gr_scheduler

        vendor_schedule = AsyncScheduler.schedule
        gr_cls_path = "vllm_gr.v1.core.sched.mlu_scheduler.MLUGRAsyncScheduler"
        scheduler = SimpleNamespace(scheduler_cls=AsyncScheduler)
        scheduler.get_scheduler_cls = lambda: {gr_cls_path: MLUGRAsyncScheduler}.get(
            scheduler.scheduler_cls, scheduler.scheduler_cls
        )
        config = SimpleNamespace(scheduler_config=scheduler)

        configure_gr_scheduler(config)
        self.assertEqual(scheduler.scheduler_cls, gr_cls_path)
        configure_gr_scheduler(config)
        self.assertIs(scheduler.get_scheduler_cls(), MLUGRAsyncScheduler)
        self.assertIs(AsyncScheduler.schedule, vendor_schedule)
        self.assertIs(MLUGRAsyncScheduler.schedule.__wrapped__, vendor_schedule)

        scheduler.scheduler_cls = type("UnqualifiedScheduler", (AsyncScheduler,), {})
        with self.assertRaisesRegex(ValueError, "requires the vendor AsyncScheduler"):
            configure_gr_scheduler(config)

    def test_beam_checks_the_live_batch_queue_capacity(self) -> None:
        from vllm_gr.v1.core.sched.mlu_scheduler import MLUGRAsyncScheduler

        check = MLUGRAsyncScheduler.validate_gr_batch_queue
        check(deque(maxlen=2), 2)
        for queue, declared_size in ((None, 2), (deque(maxlen=1), 2), (deque(maxlen=2), 1)):
            with (
                self.subTest(queue=queue, declared_size=declared_size),
                self.assertRaisesRegex(RuntimeError, "batch queue with at least two slots"),
            ):
                check(queue, declared_size)
