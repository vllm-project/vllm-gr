# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA event intervals and counts only, using the owner's existing D2H fences."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any

import torch

from vllm_gr.v1.metrics.telemetry import metrics_config

logger = logging.getLogger(__name__)
_COMPONENTS = (
    "stage_total",
    "forward",
    "constraint_select",
    "beam_select",
    "lineage_kv",
    "final_pack",
)


class GPUStageMetrics:
    def __init__(self, owner: Any, capacity: int) -> None:
        self.config = metrics_config()
        self.enabled = self.config.enabled and torch.device(owner.beam.state.device).type == "cuda"
        self.active_slot: int | None = None
        self.slots: list[dict[str, Any]] = []
        if not self.enabled:
            return
        try:
            self._allocate_slots(owner, capacity)
        except Exception:
            self.enabled = False
            self.slots.clear()
            logger.exception("CUDA timing allocation unavailable; inference continues")

    def _disable(self, operation: str) -> None:
        self.enabled = False
        self.active_slot = None
        logger.exception("CUDA metrics %s failed; inference continues", operation)

    def _allocate_slots(self, owner: Any, capacity: int) -> None:
        batch = len(owner.bindings)
        for _ in range(capacity):
            self.slots.append(
                {
                    "events": {
                        c: [
                            (torch.Event(enable_timing=True), torch.Event(enable_timing=True))
                            for _ in range(2 * batch + 1)
                        ]
                        for c in _COMPONENTS
                    },
                    "used": {},
                    "running": set(),
                    "sampled": False,
                    "candidate_width": None,
                    "width": 0,
                    "device": torch.empty(batch, dtype=torch.int32, device=owner.beam.state.device),
                    "host": torch.empty(batch, dtype=torch.int32, pin_memory=True),
                }
            )

    def begin(self, slot: int, metadata: Any, owner: Any) -> None:
        if not self.enabled:
            return
        try:
            record = self.slots[slot]
            record["sampled"] = metadata.owner_generation % self.config.sample_every == 0
            record["used"] = {}
            record["running"] = set()
            record["candidate_width"] = None
            record["width"] = 0
            self.active_slot = slot if record["sampled"] else None
            self.start("stage_total")
            self.start("forward")
        except Exception:
            self._disable("stage timing setup")

    def start(self, name: str) -> None:
        if self.active_slot is not None:
            try:
                record = self.slots[self.active_slot]
                index = record["used"].get(name, 0)
                record["events"][name][index][0].record()
                record["running"].add(name)
            except Exception:
                self._disable("event recording")

    def stop(self, name: str) -> None:
        if self.active_slot is not None:
            try:
                record = self.slots[self.active_slot]
                if name in record["running"]:
                    index = record["used"].get(name, 0)
                    record["events"][name][index][1].record()
                    record["used"][name] = index + 1
                    record["running"].remove(name)
            except Exception:
                self._disable("event recording")

    @contextmanager
    def measure(self, name: str):
        self.start(name)
        try:
            yield
        finally:
            self.stop(name)

    def snapshot(self, owner: Any, view: Any, *, final: bool = False) -> None:
        if self.active_slot is None:
            return
        try:
            record = self.slots[self.active_slot]
            batch = len(owner.bindings)
            if final:
                output = owner.final_output
                for i in range(batch):
                    start = 3 + i * output.layout.member_stride
                    record["device"][i : i + 1].copy_(output.device[start : start + 1])
                record["width"] = output.options.num_return_sequences
            else:
                record["device"].copy_(owner.beam.state.num_active_beams[:batch])
                record["width"] = view.output_width
        except Exception:
            self._disable("width snapshot")

    def enqueue_copy(self, slot: int) -> None:
        if self.enabled:
            try:
                record = self.slots[slot]
                if record["sampled"] and record["width"]:
                    record["host"].copy_(record["device"], non_blocking=True)
            except Exception:
                self._disable("width copy")

    def note_candidate_width(self, slot: int, width: int) -> None:
        if self.enabled:
            try:
                self.slots[slot]["candidate_width"] = width
            except Exception:
                self._disable("candidate width recording")

    def consume(self, slot: int) -> dict | None:
        if not self.enabled:
            return None
        record = self.slots[slot]
        result = {
            "backend": "cuda",
            "sampled": record["sampled"],
            "candidate_width": record["candidate_width"],
        }
        if record["sampled"]:
            result["timings"] = {
                name: sum(a.elapsed_time(b) for a, b in record["events"][name][:n]) / 1000
                for name, n in record["used"].items()
            }
            total = result["timings"].pop("stage_total", None)
            if total is not None:
                result["stage_seconds"] = total
            result["effective_widths"] = record["host"].tolist() if record["width"] else []
        return result
