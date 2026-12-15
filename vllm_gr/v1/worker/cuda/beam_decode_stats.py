# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-only evidence for CUDA Beam Decode execution."""

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class DecodeObservation:
    """One forward. All layers in the stage share this metadata observer."""

    kind: str = "unknown"
    layers: int = 0
    reason: str | None = None

    def record(self, kind: str, reason: str | None = None) -> None:
        if not self.layers:
            self.kind = kind
        elif self.kind != kind:
            self.kind = "mixed"
        self.layers += 1
        self.reason = self.reason or reason

    def result(self, planned: str, expected_layers: int) -> tuple[str, str | None]:
        if not self.layers or self.layers != expected_layers:
            return "unknown", self.reason or "incomplete_observation"
        if self.kind != planned:
            return self.kind, self.reason or "backend_mismatch"
        return self.kind, self.reason


@contextmanager
def observe_decode(metadata: Any) -> Iterator[DecodeObservation]:
    """Observe one eager forward or FULL capture, including all its attention layers."""
    observation = DecodeObservation()
    metadata.beam_decode_observer = observation
    try:
        yield observation
    finally:
        metadata.beam_decode_observer = None


class DecodeStats:
    """Count completed host dispatches, once per Decode stage and worker."""

    def __init__(self) -> None:
        self._counts: dict[str, Counter[str]] = {
            name: Counter()
            for name in ("planned", "actual", "eager", "replay", "fallbacks", "graph_fallbacks")
        }

    def record(
        self,
        planned: str,
        actual: str,
        *,
        replay: bool,
        reason: str | None = None,
        graph_fallback: str | None = None,
    ) -> None:
        counts = self._counts
        counts["planned"][planned] += 1
        counts["actual"][actual] += 1
        counts["replay" if replay else "eager"][actual] += 1
        if reason:
            counts["fallbacks"][reason] += 1
        if graph_fallback:
            counts["graph_fallbacks"][graph_fallback] += 1

    def snapshot(self) -> dict[str, dict[str, int]]:
        return {name: dict(counter) for name, counter in self._counts.items()}
