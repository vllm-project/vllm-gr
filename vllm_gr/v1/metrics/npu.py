# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""NPU stream intervals collected after the existing terminal packed D2H.

Intermediate NPU receipts do not fence device execution. Keep their events
until the terminal copy completes and retain each interval's original SID.
The worker owns one reusable bank; it holds no request tensors or identifiers.
"""

from __future__ import annotations

import logging
from typing import Any

from vllm_gr.v1.metrics.telemetry import metrics_config

logger = logging.getLogger(__name__)
_COMPONENTS = ("stage_total", "forward", "constraint_select", "beam_select", "final_pack")


class NPUStageMetrics:
    def __init__(self, device: Any) -> None:
        self.config = metrics_config()
        self.enabled = (
            self.config.enabled and getattr(device, "type", str(device).split(":")[0]) == "npu"
        )
        self.events: list[dict[str, tuple[Any, Any]]] = []
        self.stages: list[dict[str, Any]] = []
        self.active: dict[str, Any] | None = None
        self.last_event: Any = None
        self.sampled = False

    def _disable(self, error: Exception) -> None:
        # An event failure invalidates this worker's telemetry, never inference.
        self.enabled = False
        self.sampled = False
        self.active = None
        self.stages.clear()
        logger.warning(
            "NPU device metrics disabled after an event failure: %s",
            error,
            exc_info=(type(error), error, error.__traceback__),
        )

    def begin(self, metadata: Any) -> None:
        if not self.enabled:
            return
        try:
            if metadata.stage_index == 0:
                self.active = None
                self.stages.clear()
                self.sampled = metadata.owner_generation % self.config.sample_every == 0
                # A failed/retired session may not have reached its terminal D2H.
                # Skip sampling rather than reuse an event still in flight.
                if self.sampled and self.last_event is not None and not self.last_event.query():
                    self.sampled = False
                if self.sampled:
                    import torch_npu

                    for _ in range(len(self.events), metadata.beam_params.max_tokens):
                        self.events.append(
                            {
                                name: (
                                    torch_npu.npu.Event(enable_timing=True),
                                    torch_npu.npu.Event(enable_timing=True),
                                )
                                for name in _COMPONENTS
                            }
                        )
            if not self.sampled:
                return
            self.active = {
                "sid_level": metadata.stage_index + 1,
                "events": self.events[metadata.stage_index],
                "running": set(),
                "used": set(),
            }
            self.stages.append(self.active)
            self.start("stage_total")
            self.start("forward")
        except Exception as error:  # noqa: BLE001 - telemetry must not abort inference
            self._disable(error)

    def start(self, name: str) -> None:
        if self.active is None:
            return
        try:
            event = self.active["events"][name][0]
            event.record()
            self.last_event = event
            self.active["running"].add(name)
        except Exception as error:  # noqa: BLE001 - telemetry must not abort inference
            self._disable(error)

    def stop(self, name: str) -> None:
        if self.active is None:
            return
        try:
            if name not in self.active["running"]:
                return
            event = self.active["events"][name][1]
            event.record()
            self.last_event = event
            self.active["running"].remove(name)
            self.active["used"].add(name)
        except Exception as error:  # noqa: BLE001 - telemetry must not abort inference
            self._disable(error)

    def finish_stage(self) -> None:
        self.stop("beam_select")
        self.stop("final_pack")
        self.stop("stage_total")
        self.active = None

    def consume(self) -> dict | None:
        """Read completed intervals only; never add a wait or a device copy."""
        if not self.enabled or not self.sampled:
            return None
        try:
            if self.last_event is None or not self.last_event.query():
                return None
            stages = []
            for stage in self.stages:
                timings = {
                    name: stage["events"][name][0].elapsed_time(stage["events"][name][1]) / 1000
                    for name in stage["used"]
                }
                total = timings.pop("stage_total")
                stages.append(
                    {
                        "sampled": True,
                        "sid_level": stage["sid_level"],
                        "stage_seconds": total,
                        "timings": timings,
                    }
                )
            return {"sampled": True, "stages": stages}
        except Exception as error:  # noqa: BLE001 - telemetry must not abort inference
            self._disable(error)
            return None
        finally:
            self.stages.clear()
            self.sampled = False
