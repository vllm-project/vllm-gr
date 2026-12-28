# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Decode graph bindings, suffix banks and FULL replay."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch

from ..attention.metadata import BeamDecodeMetadata
from ..beam.state import PackedSuffixKV
from .sid_capture import DecodeBindings, bind_decode

if TYPE_CHECKING:
    from torch_npu.npu import NPUGraph

    from ..worker.model_runner import AscendModelRunner
    from .piecewise import BeamPiecewiseDescriptor


@dataclass
class DecodeGraph:
    ids: torch.Tensor
    positions: torch.Tensor
    metadata: BeamDecodeMetadata
    suffix_bank: PackedSuffixKV
    graph: NPUGraph | None = None
    output: torch.Tensor | None = None
    shorter: dict[int, DecodeGraph] = field(default_factory=dict)
    hits: set[str] = field(default_factory=set)

    @property
    def ready(self) -> bool:
        return self.graph is not None and self.output is not None


@dataclass
class PiecewiseDecode:
    descriptor: BeamPiecewiseDescriptor
    ids: torch.Tensor
    positions: torch.Tensor
    ready: bool = False


class DecodeGraphMixin:
    """Decode operations on the graph manager and its shared pool."""

    offline_beam = False
    sid_widths: tuple[int, ...] | None = None

    if TYPE_CHECKING:
        runner: AscendModelRunner
        device: torch.device
        cols: int
        steps: int
        decode: dict[tuple[int, int], DecodeGraph]
        misses: int
        replays: dict[str, int]

        def _capture(self, entry, metadata): ...

    def _capture_decode(self, batch, width):
        cache = self.runner.kv_cache
        assert cache is not None
        rows = batch * width
        bank = PackedSuffixKV.from_cache(cache.caches, batch, width, self.steps, self.device)
        table = torch.zeros((batch, self.cols), dtype=torch.int32, device=self.device)
        prefix = max(1, min(1024, self.runner.vllm_config.model_config.max_model_len - self.steps))
        lengths = torch.full((batch,), prefix, dtype=torch.int32, device=self.device)
        step = torch.ones(1, dtype=torch.int32, device=self.device)
        if self.offline_beam:
            bank.configure_first_slot_reorder()
        if bank.first_slot_layout:
            from ..ops.xllm.beam import warmup_first_slot_reorder

            # The serving stream owns the new bank. _capture waits for this
            # stream before warming the model on the capture stream.
            warmup_first_slot_reorder(bank)
        slots = torch.arange(batch, dtype=torch.int32, device=self.device)
        metadata = BeamDecodeMetadata(
            table, lengths, bank.caches, 0, step_tensor=step, beam_slots=slots
        )
        entry = DecodeGraph(
            torch.zeros(rows, dtype=torch.long, device=self.device),
            torch.full((rows,), prefix, dtype=torch.long, device=self.device),
            metadata,
            bank,
        )
        self.decode[(batch, width)] = entry
        if self.sid_widths is None:
            self._capture(entry, metadata)
            return

        # The compiler owns A2 QKV eligibility. XAttention can bind its output
        # independently, including when the bank cannot use shorter views.
        bindings = DecodeBindings.from_model(self.runner.get_model(), metadata)
        self._capture_bound_decode(entry, bindings)
        history = bank.prepare_compact_history(self.sid_widths)
        if history is None:
            return
        for live, caches in history.views.items():
            # Shorter graphs share the staging tensors and bind a view of the same bank.
            compact = replace(metadata, suffix_caches=caches)
            short = DecodeGraph(entry.ids, entry.positions, compact, bank)
            entry.shorter[live] = short
            # Only the layer index is shared. Each graph owns its pending writes and hits.
            self._capture_bound_decode(short, replace(bindings, metadata=compact))

    def _capture_bound_decode(self, entry: DecodeGraph, bindings: DecodeBindings) -> None:
        with bind_decode(bindings):
            self._capture(entry, entry.metadata)
        entry.hits.update(bindings.hits)

    def decode_bank(self, batch, width, steps):
        entry = self.decode.get((batch, width))
        if entry is not None and entry.ready and entry.suffix_bank.steps == steps:
            return entry.suffix_bank
        return None

    def _replay_decode(self, ids, positions, metadata):
        batch = metadata.prefix_lens.shape[0]
        width = ids.numel() // batch
        entry = self.decode.get((batch, width))
        if entry is not None and metadata.suffix_caches is not entry.suffix_bank.caches:
            entry = entry.shorter.get(metadata.decode_step + 1)
        if (
            entry is None
            or entry.graph is None
            or entry.output is None
            or metadata.suffix_caches is not entry.metadata.suffix_caches
            or metadata.block_table.shape[1] > self.cols
            or not 0 <= metadata.decode_step < self.steps
        ):
            self.misses += 1
            return None
        target = entry.metadata
        entry.ids.copy_(ids)
        entry.positions.copy_(positions)
        target.block_table.zero_()
        target.block_table[:, : metadata.block_table.shape[1]].copy_(metadata.block_table)
        target.prefix_lens.copy_(metadata.prefix_lens)
        assert target.step_tensor is not None
        target.step_tensor.fill_(metadata.decode_step + 1)
        # The active Beam bank is already bound to the captured addresses.
        # XAttention writes the current slot directly; no KV staging is needed.
        entry.graph.replay()
        self.replays["decode"] += 1
        return entry.output
