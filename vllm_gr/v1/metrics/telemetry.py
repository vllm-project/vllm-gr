# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Small measurement records carried by existing native output messages."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from vllm_gr.v1.metrics.hooks import TELEMETRY_KEY as TELEMETRY_KEY
from vllm_gr.v1.metrics.throughput import observe_total_prompt_samples
from vllm_gr.v1.metrics.timer import WallTimer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MetricsConfig:
    enabled: bool = True
    sample_every: int = 1
    prefix: str = "vllm_gr"
    queue_size: int = 256
    prometheus_port: int | None = None
    prometheus_addr: str = "127.0.0.1"


@lru_cache(maxsize=1)
def metrics_config() -> MetricsConfig:
    # Cache the disabled config too: malformed telemetry settings must not
    # fail scheduling, worker initialization or frontend output processing.
    setting = "VLLM_GR_METRICS_ENABLED"
    try:
        enabled = os.getenv(setting, "1")
        if enabled not in ("0", "1"):
            raise ValueError
        setting = "VLLM_GR_METRICS_SAMPLE_EVERY"
        every = int(os.getenv(setting, "1"))
        if every < 1:
            raise ValueError
        setting = "VLLM_GR_METRICS_QUEUE_SIZE"
        size = int(os.getenv(setting, "256"))
        if not 1 <= size <= 4096:
            raise ValueError
        setting = "VLLM_GR_METRICS_PREFIX"
        prefix = os.getenv(setting, "vllm_gr").rstrip(".")
        if not prefix:
            raise ValueError
        setting = "VLLM_GR_METRICS_PORT"
        raw_port = os.getenv(setting)
        port = int(raw_port) if raw_port is not None else None
        if port is not None and not 0 <= port <= 65535:
            raise ValueError
        setting = "VLLM_GR_METRICS_ADDR"
        address = os.getenv(setting, "127.0.0.1")
        if not address:
            raise ValueError
    except ValueError:
        logger.warning("Invalid %s; GR metrics disabled in this process", setting)
        return MetricsConfig(enabled=False)
    return MetricsConfig(enabled == "1", every, prefix, size, port, address)


def metric_model_name(scheduler: Any) -> str:
    config = getattr(getattr(scheduler, "vllm_config", None), "model_config", None)
    name = getattr(config, "served_model_name", None) or "gr"
    return str(name[0]) if isinstance(name, (list, tuple)) else str(name)


def stage_started(session: Any, metadata: Any, scheduled: Any, *, scheduler: Any) -> None:
    if not metrics_config().enabled:
        return
    session._metrics_dispatch_timers[metadata.dispatch_id] = WallTimer().start()
    if metadata.stage_index == 0:
        session._metrics_started = True
        device_config = getattr(getattr(scheduler, "vllm_config", None), "device_config", None)
        session._metrics_device_clock = getattr(device_config, "device_type", None) in (
            "cuda",
            "npu",
        )
        prompts = metadata.num_prompt_tokens_by_request
        work = tuple(int(scheduled.num_scheduled_tokens[r]) for r in session.request_ids)
        if all(0 <= n <= p for p, n in zip(prompts, work, strict=True)):
            session._metrics_prompt_work = tuple(zip(prompts, work, strict=True))
            # vLLM creates this ID in the frontend VllmConfig and transports it
            # to every EngineCore belonging to that serving instance.
            instance_id = getattr(getattr(scheduler, "vllm_config", None), "instance_id", "")
            total = observe_total_prompt_samples(
                len(prompts), metric_model_name(scheduler), instance_id
            )
            session._metrics_prompt_total_window_samples = total
            session._metrics_prompt_aggregation_error = total is None


def stage_finished(session: Any, metadata: Any, result: Any, *, error: bool) -> dict:
    timer = session._metrics_dispatch_timers.pop(metadata.dispatch_id, None)
    if timer is None:
        return {}
    elapsed = timer.stop()
    device = getattr(result, "metrics", None)
    if isinstance(device, dict) and device.get("backend") in ("cuda", "npu"):
        session._metrics_device_clock = True
    device_clock = getattr(session, "_metrics_device_clock", False)
    terminal = getattr(result, "terminal_result", None)
    successful = (
        not error
        and result is not None
        and getattr(result, "produced_token_count", 0) == 1
        and (terminal is None or terminal.failure is None)
    )
    if successful and not device_clock:
        if metadata.stage_index == 0:
            session._metrics_prefill_seconds = elapsed
            session._metrics_decode_timer = WallTimer().start()
        if (
            metadata.stage_index == session.total_stages - 1
            and session._metrics_decode_timer is not None
        ):
            seconds = session._metrics_decode_timer.stop()
            session._metrics_decode_seconds = 0.0 if session.total_stages == 1 else seconds
    value = {
        "version": 1,
        "generation": session.owner_generation,
        "dispatch_id": metadata.dispatch_id,
        "sid_level": metadata.stage_index + 1,
        "batch_size": session.batch_size,
    }
    if not device_clock:
        value["stage_seconds"] = elapsed
    if metadata.stage_index == 0:
        value["prompt_work"] = session._metrics_prompt_work
        total = session._metrics_prompt_total_window_samples
        if total is not None:
            value["prompt_samples_total_window_100ms"] = total
        if session._metrics_prompt_aggregation_error:
            value["prompt_samples_aggregation_error"] = True
        if successful and not device_clock:
            value["prefill_seconds"] = elapsed
    if not error and result is not None:
        from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView

        view = BeamBatchExecutionView.from_stage_metadata(metadata)
        candidate_width = (device or {}).get("candidate_width")
        value["widths"] = (
            view.input_width,
            view.output_width,
            candidate_width if type(candidate_width) is int else view.candidate_top_k,
        )
        if isinstance(device, dict):
            value["device"] = device
            if successful and device_clock and device.get("sampled", False):
                totals = session._metrics_device_stage_seconds
                for stage in device.get("stages", (device,)):
                    sid = stage.get("sid_level", metadata.stage_index + 1)
                    seconds = stage.get("stage_seconds")
                    if (
                        type(sid) is int
                        and 1 <= sid <= session.total_stages
                        and type(seconds) in (int, float)
                        and math.isfinite(seconds)
                        and seconds >= 0
                    ):
                        totals[sid] = seconds
                if 1 in totals and session._metrics_prefill_seconds is None:
                    session._metrics_prefill_seconds = totals[1]
                    value["prefill_seconds"] = totals[1]
                if set(totals) == set(range(1, session.total_stages + 1)):
                    # CUDA sends each completed SID separately; NPU sends all
                    # SIDs after terminal D2H. Both use the same phase boundaries.
                    session._metrics_decode_seconds = sum(
                        totals[sid] for sid in range(2, session.total_stages + 1)
                    )
    return value


def terminal_metrics(session: Any, result: Any) -> dict:
    if not metrics_config().enabled or not session._metrics_started:
        return {}
    value = {
        "version": 1,
        "generation": session.owner_generation,
        "terminal": True,
        "result_counts": [0] * session.batch_size,
        "invalid_counts": {},
    }
    if result.failure is not None:
        value["failure"] = result.failure.code
        return value
    # Columnar results expose their count without decoding IDs, scores or parents.
    items = getattr(result.output, "items", ())
    seen = set()
    for item in items:
        index = getattr(item, "item_index", None)
        sequences = getattr(item, "sequences", ())
        count = (
            len(sequences)
            if isinstance(sequences, (tuple, list))
            else getattr(sequences, "count", 0)
        )
        if type(index) is int and 0 <= index < session.batch_size and index not in seen:
            seen.add(index)
            if type(count) is int and count >= 0:
                value["result_counts"][index] = count
        else:
            value["invalid_counts"]["malformed_result"] = (
                value["invalid_counts"].get("malformed_result", 0) + 1
            )
    if session._metrics_decode_seconds is not None:
        value["decode_seconds"] = session._metrics_decode_seconds
        if session._metrics_prefill_seconds is not None:
            value["prefill_decode_seconds"] = (
                session._metrics_prefill_seconds + session._metrics_decode_seconds
            )
    return value
