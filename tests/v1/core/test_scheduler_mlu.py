# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Verify scheduler selection on the vendor stack."""

from importlib.util import find_spec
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
