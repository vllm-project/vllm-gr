# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare eligible CUDA Beam algorithms during worker startup."""

from __future__ import annotations

from collections.abc import Callable
from statistics import median
from typing import TypeVar

import torch

from vllm_gr.logger import init_logger

logger = init_logger(__name__)

_Choice = TypeVar("_Choice")


_SAMPLES_PER_ROUND = 5
_NEAR_TIE_RATIO = 1.10


def fastest_cuda(
    choices: list[_Choice],
    run: Callable[[_Choice], None],
    device: torch.device,
    label: str,
) -> _Choice:
    """Time warmed choices at startup, preferring caller order for near ties."""
    if len(choices) == 1:
        return choices[0]

    stream = torch.cuda.current_stream(device)
    samples: dict[_Choice, list[float]] = {choice: [] for choice in choices}
    for choice in choices:
        run(choice)

    # For a close race, continue the rotation once and pool both rounds.
    for first in (0, _SAMPLES_PER_ROUND):
        events: list[tuple[_Choice, torch.Event, torch.Event]] = []
        for i in range(first, first + _SAMPLES_PER_ROUND):
            offset = i % len(choices)
            for choice in choices[offset:] + choices[:offset]:
                start = torch.Event(device=device, enable_timing=True)
                end = torch.Event(device=device, enable_timing=True)
                start.record(stream)
                run(choice)
                end.record(stream)
                events.append((choice, start, end))
        stream.synchronize()
        for choice, start, end in events:
            samples[choice].append(start.elapsed_time(end))
        timings = {c: median(times) for c, times in samples.items()}
        limit = min(timings.values()) * _NEAR_TIE_RATIO
        contenders = [c for c in choices if timings[c] <= limit]
        if len(contenders) == 1:
            break
    best = contenders[0]
    logger.info(
        "CUDA Beam %s median_ms=%s selected=%s",
        label,
        {str(c): round(ms, 5) for c, ms in timings.items()},
        best,
    )
    return best
