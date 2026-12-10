# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Fail-open boundaries for optional metrics hooks."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)
TELEMETRY_KEY = "gr_metrics"
TELEMETRY_MODEL_KEY = "gr_metrics_model_name"
TELEMETRY_ONLY_KEY = "gr_metrics_only"


def check_metric_payload(value: dict[str, Any]) -> None:
    # Check only telemetry before attaching it to an otherwise valid IPC frame.
    import msgspec

    msgspec.msgpack.encode(value)


def record_metric(metrics: Any, method: str, *args: Any, **kwargs: Any) -> None:
    if metrics is None:
        return
    try:
        getattr(metrics, method)(*args, **kwargs)
    except Exception:
        logger.exception("GR metrics hook %s failed; inference continues", method)
