# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""TND and BSND Prefill capture, task updates and replay."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from ..attention.metadata import AscendMetadataBuilder
from . import _cleanup_on_graph_error
from .bsnd_last_row import (
    BSND_KEY,
    LAST_ROW_KEY,
    LastRowCapture,
    plan_last_row,
    qualify_last_row,
)
from .tensor_binding import graph_tensor_binding

if TYPE_CHECKING:
    from torch_npu.npu import NPUGraph

    from ..attention.kv_cache import PagedKVCache
    from ..worker.model_runner import AscendModelRunner
    from .manager import RepeatRoute


logger = logging.getLogger(__name__)


def padded_tnd_lengths(query_starts, seq_lens, bucket):
    """Extend the final request behind its real query and KV tokens."""
    pad = bucket - query_starts[-1]
    if pad < 0:
        raise ValueError("Prefill exceeds its graph bucket")
    q_ends = list(query_starts[1:])
    kv_lens = list(seq_lens)
    q_ends[-1] += pad
    kv_lens[-1] += pad
    return q_ends, kv_lens


def parse_bsnd_specs(raw, buckets):
    specs = set()
    for item in raw.split(";"):
        if not item.strip():
            continue
        total, batch = map(int, item.split(","))
        if total not in buckets or batch not in (1, 2, 4) or total % batch:
            raise ValueError("BSND requires configured T divisible by B in (1, 2, 4)")
        specs.add((total, batch))
    return tuple(sorted(specs))


@dataclass
class PrefillGraph:
    layout: str
    capacity: int
    batch: int
    ids: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    scratch_slots: torch.Tensor | None
    block_table: torch.Tensor
    max_kvlen: int
    graph: NPUGraph | None = None
    output: torch.Tensor | None = None
    compact: torch.Tensor | None = None
    capturing: bool = False
    repeat_planned: bool = False
    tasks: list = field(default_factory=list)
    workspaces: dict = field(default_factory=dict)
    lses: dict = field(default_factory=dict)
    shared_workspaces: list[torch.Tensor] | None = None
    zero_cache: PagedKVCache | None = field(default=None, repr=False)
    last_row: LastRowCapture | None = None
    _last_update_signature: tuple[Any, ...] | None = field(default=None, init=False, repr=False)

    @property
    def ready(self) -> bool:
        return (
            self.graph is not None
            and self.output is not None
            and (
                self.layout != "BSND"
                or self.compact is not None
                or (self.last_row is not None and self.last_row.ready)
            )
        )

    def fia(self, kwargs, output):
        """Bind FIA to a fixed workspace; record only host-varying TND tasks."""
        import torch_npu

        q = kwargs["query"]
        k = kwargs["key"]
        key = (
            tuple(q.shape),
            tuple(k.shape),
            q.dtype,
            kwargs["num_query_heads"],
            kwargs["num_key_value_heads"],
            kwargs["softmax_scale"],
        )
        workspace = self.workspaces.get(key)
        if workspace is None:
            ws_kwargs = dict(kwargs)
            if self.layout == "TND":
                ws_kwargs["actual_seq_kvlen"] = [self.max_kvlen] * len(kwargs["actual_seq_qlen"])
            workspace = torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(**ws_kwargs)
            if self.shared_workspaces is not None:
                for candidate in self.shared_workspaces:
                    if (
                        candidate.dtype == workspace.dtype
                        and candidate.device == workspace.device
                        and candidate.numel() >= workspace.numel()
                    ):
                        workspace = candidate
                        break
                else:
                    # Preserve all buffers already bound to a captured graph.
                    self.shared_workspaces.append(workspace)
            self.workspaces[key] = workspace
        lse = self.lses.get(key)
        if lse is None:
            lse = torch.empty(1, dtype=output.dtype, device=output.device)
            self.lses[key] = lse
        args = dict(kwargs, workspace=workspace, out=[output, lse])
        operation = torch_npu.npu_fused_infer_attention_score_v2.out
        if self.capturing and self.layout == "TND":
            stream = torch.npu.current_stream()
            torch.npu.graph_task_group_begin(stream)
            with _cleanup_on_graph_error(torch.npu.graph_task_group_end, stream):
                operation(**args)
            handle = torch.npu.graph_task_group_end(stream)
            # The graph pool owns its intermediate storage. Keep pointer
            # aliases for the update rather than retaining all layer activations.
            weak = torch_npu._C._weak_ref_tensor
            retained = {
                key: weak(value) if isinstance(value, torch.Tensor) else value
                for key, value in args.items()
            }
            retained["out"] = [weak(output), weak(lse)]
            self.tasks.append((handle, retained))
            self._last_update_signature = None
        else:
            operation(**args)
        if self.last_row is not None:
            self.last_row.note_attention(output)

    def update(self, stream, q_ends, kv_lens, block_table):
        import torch_npu

        serving = torch.npu.current_stream()
        signature = (serving, tuple(q_ends), tuple(kv_lens), graph_tensor_binding(block_table))
        # Replay copies live page IDs into the same bound table before this call.
        if signature == self._last_update_signature:
            return

        self._last_update_signature = None
        with torch.npu.stream(stream):
            stream.wait_stream(serving)
            for handle, args in self.tasks:
                runtime = dict(
                    args,
                    actual_seq_qlen=q_ends,
                    actual_seq_kvlen=kv_lens,
                    block_table=block_table,
                )
                torch.npu.graph_task_update_begin(stream, handle)
                with _cleanup_on_graph_error(torch.npu.graph_task_update_end, stream):
                    torch_npu.npu_fused_infer_attention_score_v2.out(**runtime)
                torch.npu.graph_task_update_end(stream)
        serving.wait_stream(stream)
        self._last_update_signature = signature


class PrefillGraphMixin:
    """Prefill operations on the graph manager and its shared pool."""

    if TYPE_CHECKING:
        runner: AscendModelRunner
        device: torch.device
        cols: int
        max_batch: int
        max_kvlen: int
        use_zero_page: bool
        extra_blocks: int
        prefill: dict[
            tuple[str, int, int] | tuple[str, tuple[int, ...], tuple[int, ...]], PrefillGraph
        ]
        repeat_routes: dict[tuple[int, int], RepeatRoute]
        bsnd_specs: tuple[tuple[int, int], ...]
        buckets: tuple[int, ...]
        update_stream: object
        misses: int
        replays: dict[str, int]
        last_prefill_replay: tuple[str, int] | None
        _task_update_error: BaseException | None

        def _capture(self, entry, metadata): ...

    def _capture_last_row(self):
        full = self.prefill[BSND_KEY]
        if (
            not full.ready
            or not isinstance(full.output, torch.Tensor)
            or full.output.shape != (1024, 2048)
            or full.output.dtype != torch.bfloat16
        ):
            return
        plan = plan_last_row(self.runner)
        if plan is None:
            return
        self._capture_prefill(*BSND_KEY, last_row=plan)
        compact = self.prefill[LAST_ROW_KEY]
        vocab = self.runner.vllm_config.model_config.get_vocab_size()
        if not qualify_last_row(full, compact, vocab):
            self.runner.synchronize()
            assert compact.graph is not None
            compact.graph.reset()
            del self.prefill[LAST_ROW_KEY]
            logger.warning("BSND last-row qualification failed, keeping the full Prefill graph")

    def _capture_prefill(
        self, layout, total, batch, *, shared_workspaces=None, repeat_full=None, last_row=None
    ):
        cache = self.runner.kv_cache
        assert cache is not None
        if self.use_zero_page:
            if layout != "TND" or self.extra_blocks != 1 or cache.block_size != 128:
                raise RuntimeError("Invalid protected TND page layout")
            slots = torch.full((total,), -1, dtype=torch.int32, device=self.device)
            scratch_slots = None
        else:
            scratch_base = cache.num_blocks * cache.block_size
            scratch_slots = torch.arange(
                scratch_base, scratch_base + total, dtype=torch.int32, device=self.device
            )
            slots = scratch_slots.clone()
        table = torch.zeros((self.max_batch, self.cols), dtype=torch.int32, device=self.device)
        entry = PrefillGraph(
            layout,
            total,
            batch,
            torch.zeros(total, dtype=torch.long, device=self.device),
            torch.zeros(total, dtype=torch.long, device=self.device),
            slots,
            scratch_slots,
            table,
            self.max_kvlen,
            shared_workspaces=shared_workspaces,
            last_row=last_row,
        )
        lengths = [total // batch + (i < total % batch) for i in range(batch)]
        starts = [0]
        for length in lengths:
            starts.append(starts[-1] + length)
        if self.use_zero_page:
            # Bind the exact owner, including the zero-block profiling cache.
            # PagedKVCache zero-initializes the extra page outside scheduler ownership.
            entry.zero_cache = cache
            table.fill_(cache.num_blocks)
        elif layout == "TND":
            # Dummy reads are confined to graph-owned scratch pages.
            page = cache.num_blocks
            dummy_slots: list[int] = []
            for i, length in enumerate(lengths):
                pages = (length + cache.block_size - 1) // cache.block_size
                table[i, :pages].copy_(
                    torch.arange(page, page + pages, dtype=torch.int32, device=self.device)
                )
                dummy_slots.extend(range(page * cache.block_size, page * cache.block_size + length))
                page += pages
            entry.slots.copy_(torch.tensor(dummy_slots, dtype=torch.int32, device=self.device))
        metadata = AscendMetadataBuilder.build_native(
            tuple(starts),
            tuple(lengths),
            table[:batch],
            entry.slots,
            self.runner._mask(),
            graph_prefill=entry,
        )
        key = (
            ("repeat", total, repeat_full)
            if repeat_full
            else (layout, total, batch if layout == "BSND" else 0)
        )
        if last_row is not None:
            key = LAST_ROW_KEY
        self.prefill[key] = entry
        self._capture(entry, metadata)
        if layout == "BSND" and last_row is None:
            entry.compact = torch.empty_like(entry.output)

    def _capture_cached_prefill(self, starts, lengths):
        cache = self.runner.kv_cache
        assert cache is not None
        block = cache.block_size
        page = cache.num_blocks
        batch, total = len(lengths), starts[-1]
        cols = (max(lengths) + block - 1) // block
        table = torch.zeros((batch, cols), dtype=torch.int32, device=self.device)
        slots: list[int] = []
        positions: list[int] = []
        for i, length in enumerate(lengths):
            cached = length - (starts[i + 1] - starts[i])
            pages = (length + block - 1) // block
            table[i, :pages].copy_(
                torch.arange(page, page + pages, dtype=torch.int32, device=self.device)
            )
            positions.extend(range(cached, length))
            slots.extend(range(page * block + cached, page * block + length))
            page += pages
        mapping = torch.tensor(slots, dtype=torch.int32, device=self.device)
        entry = PrefillGraph(
            "BNSD",
            total,
            batch,
            torch.zeros(total, dtype=torch.long, device=self.device),
            torch.tensor(positions, dtype=torch.long, device=self.device),
            mapping,
            mapping,
            table,
            self.max_kvlen,
        )
        # No graph_prefill override: capture the same per-request paged FIA
        # calls as BF16 eager, without padding the projection or final row.
        metadata = AscendMetadataBuilder.build_native(
            starts, lengths, table, mapping, self.runner._mask()
        )
        self.prefill[("BNSD", starts, lengths)] = entry
        self._capture(entry, metadata)

    def _replay_prefill(self, ids, positions, metadata, *, user_kv_prefill=None):
        if metadata.block_table is None or metadata.slot_mapping is None:
            return None
        starts = metadata.query_start_loc
        counts = [y - x for x, y in zip(starts, starts[1:])]
        batch = len(counts)
        total = ids.numel()
        if user_kv_prefill is not None:
            cache = self.runner.kv_cache
            assert cache is not None
            prompt = user_kv_prefill.prompt_tokens
            pages = (prompt + cache.block_size - 1) // cache.block_size
            if (
                tuple(starts) != (0, total)
                or tuple(metadata.seq_lens) != (prompt,)
                or user_kv_prefill.cached_tokens != prompt - total
                or metadata.block_table.ndim != 2
                or metadata.block_table.shape[0] != 1
                or metadata.block_table.shape[1] < pages
                or metadata.slot_mapping.numel() != total
            ):
                self.misses += 1
                return None
        elif counts == list(metadata.seq_lens):
            for capacity, b in self.bsnd_specs:
                if b == batch and max(counts) <= capacity // batch:
                    entry = self.prefill.get(("BSND", capacity, batch))
                    if entry is not None and entry.ready:
                        return self._replay_bsnd(entry, ids, positions, metadata, counts)
        buckets = (total,) if user_kv_prefill is not None else self.buckets
        for bucket in buckets:
            if bucket < total:
                continue
            repeat = user_kv_prefill is not None and user_kv_prefill.repeat
            if repeat:
                shape = (user_kv_prefill.prompt_tokens, total)
                route = self.repeat_routes.get(shape)
                if route is None:
                    self.misses += 1
                    return None
                bucket = route.rows
                key = route.key(*shape)
            else:
                key = ("TND", bucket, 0)
            entry = self.prefill.get(key)
            if (
                entry is None
                or entry.graph is None
                or entry.output is None
                or batch > self.max_batch
            ):
                continue
            q_ends, kv_lens = padded_tnd_lengths(starts, metadata.seq_lens, bucket)
            if max(kv_lens) > self.max_kvlen or metadata.block_table.shape[1] > self.cols:
                continue
            cache = self.runner.kv_cache
            assert cache is not None
            block_size = cache.block_size
            protected = entry.zero_cache is not None
            if protected and (
                entry.zero_cache is not cache
                or not metadata.fresh_disjoint
                or user_kv_prefill is not None
                or counts != list(metadata.seq_lens)
                or starts[0] != 0
                or starts[-1] != total
                or metadata.slot_mapping.shape != (total,)
                or metadata.slot_mapping.dtype != torch.int32
                or metadata.block_table.shape[0] != batch
            ):
                continue
            if total < bucket:
                entry.ids[total:].zero_()
                entry.positions[total:].zero_()
                if entry.scratch_slots is None:
                    # Clear stale real slots even when FIA reuses its last task signature.
                    entry.slots[total:].fill_(-1)
                else:
                    # Route padding before the page boundary to unused scratch slots.
                    # Start the remaining writes at the first appended scratch page.
                    page_boundary = min(bucket, total + (-metadata.seq_lens[-1] % block_size))
                    new_slots = bucket - page_boundary
                    entry.slots[total:page_boundary].copy_(
                        entry.scratch_slots[new_slots : bucket - total]
                    )
                    entry.slots[page_boundary:].copy_(entry.scratch_slots[:new_slots])
            entry.ids[:total].copy_(ids)
            entry.positions[:total].copy_(positions)
            entry.slots[:total].copy_(metadata.slot_mapping)
            table = entry.block_table[:batch]
            cols = metadata.block_table.shape[1]
            table[:, :cols].copy_(metadata.block_table)
            if cols < self.cols:
                table[:, cols:].zero_()
            old_pages = (metadata.seq_lens[-1] + block_size - 1) // block_size
            new_pages = (kv_lens[-1] + block_size - 1) // block_size
            if protected and new_pages > old_pages:
                # Only newly appended logical pages alias the read-only page.
                # Leave the live partial page and right-down causal mask intact.
                table[-1, old_pages:new_pages].fill_(cache.num_blocks)
            elif new_pages > old_pages:
                table[-1, old_pages:new_pages].copy_(
                    torch.arange(
                        cache.num_blocks,
                        cache.num_blocks + new_pages - old_pages,
                        dtype=torch.int32,
                        device=self.device,
                    )
                )
            try:
                entry.update(self.update_stream, q_ends, kv_lens, table)
            except BaseException as error:
                # A partially updated task sequence cannot safely fall back or replay.
                self._task_update_error = error
                raise
            entry.graph.replay()
            self.replays["TND"] += 1
            if repeat:
                self.replays["repeat"] = self.replays.get("repeat", 0) + 1
            self.last_prefill_replay = ("TND", bucket)
            return entry.output[:total]
        if user_kv_prefill is None:
            entry = self.prefill.get(("BNSD", tuple(starts), tuple(metadata.seq_lens)))
            if (
                entry is not None
                and entry.graph is not None
                and entry.output is not None
                and metadata.causal_mask is self.runner._mask()
                and metadata.block_table.shape == entry.block_table.shape
                and ids.shape == entry.ids.shape
                and positions.shape == entry.positions.shape
                and metadata.slot_mapping.shape == entry.slots.shape
            ):
                entry.ids.copy_(ids)
                entry.positions.copy_(positions)
                entry.slots.copy_(metadata.slot_mapping)
                entry.block_table.copy_(metadata.block_table)
                entry.graph.replay()
                self.replays["BNSD"] += 1
                self.last_prefill_replay = ("BNSD", total)
                return entry.output
        self.misses += 1
        return None

    def _replay_bsnd(self, entry, ids, positions, metadata, counts):
        width = entry.capacity // entry.batch
        if all(length == width for length in counts):
            entry.ids.copy_(ids)
            entry.positions.copy_(positions)
            entry.slots.copy_(metadata.slot_mapping)
            entry.graph.replay()
            self.replays["BSND"] += 1
            self.last_prefill_replay = ("BSND", entry.capacity)
            return entry.output
        entry.ids.zero_()
        entry.positions.zero_()
        assert entry.scratch_slots is not None
        entry.slots.copy_(entry.scratch_slots)
        offset = 0
        for i, length in enumerate(counts):
            dst = slice(i * width, i * width + length)
            src = slice(offset, offset + length)
            entry.ids[dst].copy_(ids[src])
            entry.positions[dst].copy_(positions[src])
            entry.slots[dst].copy_(metadata.slot_mapping[src])
            offset += length
        entry.graph.replay()
        offset = 0
        for i, length in enumerate(counts):
            entry.compact[offset : offset + length].copy_(
                entry.output[i * width : i * width + length]
            )
            offset += length
        self.replays["BSND"] += 1
        self.last_prefill_replay = ("BSND", entry.capacity)
        return entry.compact[:offset]
