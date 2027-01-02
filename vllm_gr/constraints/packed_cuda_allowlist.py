# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bounded per-worker CUDA Graph cache for packed offline SID inputs."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import replace
from threading import Lock

import numpy as np
import torch

from vllm_gr.config.models import MULTI_TRIE_CONSTRAINT_TABLE_FORMAT
from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
from vllm_gr.constraints.table import (
    MAX_CONSTRAINT_TABLE_BYTES,
    validate_constraint_table_metadata,
)
from vllm_gr.ops.cuda.packed_sid_csr import build_csr
from vllm_gr.v1.beam.batch_contracts import PackedSIDPayload


class _Bucket:
    """One stable address set for a batch size and total capacity."""

    def __init__(self, batch: int, n: int, lookup: torch.Tensor, vocab: int, capture: bool):
        # Force root offset lookup for a single prompt too. The single-Trie
        # selector otherwise treats the tensor capacity as the live degree.
        batch = max(2, batch)
        self.retired = torch.Event()
        self.uploaded = torch.Event()
        device = lookup.device
        self.host = torch.empty((n, 3), dtype=torch.int32, pin_memory=True)
        self.bounds = torch.empty(batch + 1, dtype=torch.int32, pin_memory=True)
        self.values = torch.zeros_like(self.host, device=device)
        self.offsets = torch.zeros_like(self.bounds, device=device)
        self.arrays = tuple(
            self.values.new_empty(length, dtype=torch.int64 if i == 4 else torch.int32)
            for i, length in enumerate((batch + 1, n, batch * vocab + 1, n, n, n + 1, n))
        )
        self.replays = 0
        self.args = (self.values, self.offsets, lookup, vocab, self.arrays)
        self.graph = torch.cuda.CUDAGraph() if capture else None
        if self.graph is None:
            return
        stream = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]
        side.wait_stream(stream)
        with torch.cuda.stream(side):
            build_csr(*self.args)
            with torch.cuda.graph(self.graph, stream=side):
                build_csr(*self.args)
        stream.wait_stream(side)

    def run(self, packed: PackedSIDPayload, base: CUDAConstraintBackend) -> CUDAConstraintBackend:
        used = int(packed.offsets[-1])
        stream = torch.cuda.current_stream(self.values.device)
        # Not-yet-recorded events are complete. Eager and graph replay must
        # both fence the previous user before rewriting host or device inputs.
        stream.wait_event(self.retired)
        if not self.uploaded.query():
            self.host = torch.empty_like(self.host, pin_memory=True)
            self.bounds = torch.empty_like(self.bounds, pin_memory=True)
        self.host[:used].numpy()[:] = packed.values
        self.values[:used].copy_(self.host[:used], non_blocking=True)
        self.bounds.numpy()[: len(packed.offsets)] = packed.offsets
        self.bounds.numpy()[len(packed.offsets) :] = used
        self.offsets.copy_(self.bounds, non_blocking=True)
        self.uploaded.record(stream)
        if self.graph is None:
            build_csr(*self.args)
        else:
            self.graph.replay()
            self.replays += 1
        # Offsets determine live lengths. A larger view only affects the
        # binary search range, whose unused tail contains sentinel keys.
        a = p = t = used
        d0, d1, d2 = component_bounds(packed)
        roots, first, rows, second, pairs, ends, third = self.arrays
        total = 4 * (roots.numel() + a + rows.numel() + 4 * p + 1 + t)
        meta = replace(
            base.info.table_metadata,
            format=MULTI_TRIE_CONSTRAINT_TABLE_FORMAT,
            artifact_digest=None,
            trie_count=roots.numel() - 1,
            max_prefix1_degree=d1,
            max_prefix2_degree=d2,
            total_bytes=total,
        )
        validate_constraint_table_metadata(meta)
        backend = CUDAConstraintBackend(
            first_token_ids=first[:a],
            first_token_offsets=roots,
            max_first_degree=d0,
            prefix1_offsets=rows,
            prefix1_values=second[:p],
            prefix1_pair_keys=pairs[:p],
            prefix2_value_offsets=ends[: p + 1],
            prefix2_values=third[:t],
            vocab_slice=base.vocab_slice,
            info=replace(base.info, table_metadata=meta, device_memory_bytes=total),
        )
        backend.mark_ready()
        return backend


def component_bounds(packed: PackedSIDPayload) -> tuple[int, int, int]:
    """A stage cannot have more children than its root size or code range."""

    def span(stage: int) -> int:
        column = packed.values[:, stage]
        # Prefixes never cross roots. A global bound over unrelated ID ranges
        # can select a much larger sort tile and a different LSE reduction.
        starts = packed.offsets[:-1]
        lo = np.minimum.reduceat(column, starts)
        hi = np.maximum.reduceat(column, starts)
        return int(np.minimum(hi - lo + 1, np.diff(packed.offsets)).max())

    return span(0), span(1), span(2)


class PackedBuilder:
    """Lease output views until retirement. Never cache a request or its answer."""

    def __init__(
        self, vocab: Mapping[str, int], base: CUDAConstraintBackend, *, capture: bool = True
    ):
        self.capture = capture
        self.replays = 0
        self.device = base.tables()[0].device
        self.vocab_size = base.info.table_metadata.vocab_size
        self.window = base.projected_vocab_window
        if self.vocab_size > 1 << 18:
            raise ValueError("packed OneRec keys require at most 18-bit token IDs")
        start, width = self.window
        ids = [vocab.get(f"<s_{stage}_{i}>", -1) for stage in "abc" for i in range(8192)]
        if len(set(ids)) != len(ids) or any(not start <= token < start + width for token in ids):
            raise ValueError("device SID tables require the complete OneRec projection")
        self.lookup = torch.tensor(
            ids,
            dtype=torch.int32,
            device=self.device,
        )
        self.buckets: OrderedDict[tuple[int, int], _Bucket] = OrderedDict()
        self.captures = 0
        self._lock = Lock()

    @contextmanager
    def borrow(
        self, packed: PackedSIDPayload, base: CUDAConstraintBackend
    ) -> Iterator[CUDAConstraintBackend]:
        batch = len(packed.offsets) - 1
        packed.validate(batch)
        capacity = max(256, 1 << (int(packed.offsets[-1]) - 1).bit_length())
        if (
            batch > 32
            or capacity > 1 << 20
            or 4 * (max(2, batch) * self.vocab_size + 6 * capacity + batch + 3)
            > MAX_CONSTRAINT_TABLE_BYTES
        ):
            raise ValueError("packed SID batch exceeds workspace capacity")
        if (
            not base.is_ready
            or base.tables()[0].device != self.device
            or base.info.table_metadata.vocab_size != self.vocab_size
            or base.projected_vocab_window != self.window
        ):
            raise ValueError("packed builder is bound to the startup projection and device")
        key = batch, capacity
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("packed SID workspace is already in use")
        try:
            if key not in self.buckets:
                if len(self.buckets) == 2:
                    _, oldest = self.buckets.popitem(last=False)
                    # Only the eviction path may wait for an outstanding owner.
                    if not oldest.retired.query():
                        oldest.retired.synchronize()
                self.buckets[key] = _Bucket(
                    batch, capacity, self.lookup, self.vocab_size, self.capture
                )
                self.captures += int(self.capture)
            self.buckets.move_to_end(key)
            bucket = self.buckets[key]
            try:
                with closing(bucket.run(packed, base)) as backend:
                    self.replays += int(self.capture)
                    yield backend
            finally:
                bucket.retired.record(torch.cuda.current_stream(self.device))
        finally:
            self._lock.release()
