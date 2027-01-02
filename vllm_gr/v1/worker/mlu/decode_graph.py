# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Own the model-forward graphs for one Cambricon GR Decode runner."""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm_mlu.compilation.mlu_graph import preserve_pinned_memory

if TYPE_CHECKING:
    from collections.abc import Callable

_MAX_PROMPT_LENGTHS = 4


@dataclass(slots=True)
class _DecodeReplay:
    graph: torch.mlu.MLUGraph
    input_ids: torch.Tensor
    positions: torch.Tensor
    prompt_blocks: torch.Tensor
    active_rows: torch.Tensor
    hidden: torch.Tensor


class MLUBeamDecodeGraph:
    """Cache both suffix stages for a bounded set of exact prompt lengths."""

    def __init__(
        self,
        device: torch.device,
        forward: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor, int], torch.Tensor
        ],
    ) -> None:
        self._device = device
        self._forward = forward
        self._capture_stream = torch.mlu.Stream(device=device)
        self._entries: OrderedDict[int, dict[int, _DecodeReplay]] = OrderedDict()
        self._replayed: Counter[tuple[int, int]] = Counter()
        self._captures = 0
        self._evictions = 0
        self._replays = 0

    def run(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        prompt_blocks: torch.Tensor,
        prompt_length: int,
        active_rows: torch.Tensor,
        suffix_length: int,
    ) -> torch.Tensor:
        by_suffix = self._entries.get(prompt_length)
        entry = by_suffix.get(suffix_length) if by_suffix is not None else None
        if entry is None:
            # Warm the native kernels first. Both calls write the same current
            # suffix slot and leave the prior suffix and native KV pages intact.
            self._forward(
                input_ids, positions, prompt_blocks, prompt_length, active_rows, suffix_length
            )
            graph = torch.mlu.MLUGraph()
            static_ids = input_ids.clone()
            static_positions = positions.clone()
            static_blocks = prompt_blocks.clone()
            static_active_rows = active_rows.clone()
            with preserve_pinned_memory(), torch.mlu.graph(graph, stream=self._capture_stream):
                hidden = self._forward(
                    static_ids,
                    static_positions,
                    static_blocks,
                    prompt_length,
                    static_active_rows,
                    suffix_length,
                )
            entry = _DecodeReplay(
                graph, static_ids, static_positions, static_blocks, static_active_rows, hidden
            )
            if by_suffix is None:
                # Keep existing captures available until the new shape is ready.
                if len(self._entries) == _MAX_PROMPT_LENGTHS:
                    torch.mlu.current_stream(self._device).synchronize()
                    self._release(next(iter(self._entries)))
                    self._evictions += 1
                self._entries[prompt_length] = {suffix_length: entry}
            else:
                by_suffix[suffix_length] = entry
            self._captures += 1
        else:
            entry.input_ids.copy_(input_ids)
            # Position is a function of the exact prompt length and suffix key.
            entry.prompt_blocks.copy_(prompt_blocks)
            entry.active_rows.copy_(active_rows)
        self._entries.move_to_end(prompt_length)
        entry.graph.replay()
        self._replayed[prompt_length, suffix_length] += 1
        self._replays += 1
        return entry.hidden

    def status(self) -> dict:
        return {
            "captured": {
                str(length): sorted(by_suffix)
                for length, by_suffix in sorted(self._entries.items())
            },
            "replayed": {f"{length}:{suffix}": n for (length, suffix), n in self._replayed.items()},
            "captures": self._captures,
            "evictions": self._evictions,
            "replays": self._replays,
            "fallback": {},
        }

    def _release(self, prompt_length: int) -> None:
        for entry in self._entries.pop(prompt_length).values():
            entry.graph.reset()
        # Keep the telemetry bounded with the same lifetime as its graphs.
        for suffix in (1, 2):
            self._replayed.pop((prompt_length, suffix), None)

    def close(self) -> None:
        if self._entries:
            torch.mlu.current_stream(self._device).synchronize()
        for length in tuple(self._entries):
            self._release(length)
