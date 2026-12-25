# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compose GR Beam scheduling with the native Cambricon scheduler."""

from vllm_mlu.v1.core.sched.async_scheduler import (
    AsyncScheduler as VendorAsyncScheduler,
)

from vllm_gr.v1.core.sched.gr_scheduler import GRSchedulerMixin


class MLUGRAsyncScheduler(GRSchedulerMixin, VendorAsyncScheduler):
    """Run GR admission and dispatch around Cambricon scheduling."""
