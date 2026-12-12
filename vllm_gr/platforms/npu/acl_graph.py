# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker-owned ACL Graphs for GR Prefill and Beam Decode only."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from .attention import AscendAttentionMetadata, AscendMetadataBuilder, BeamDecodeMetadata
from .beam_state import PackedSuffixKV

if TYPE_CHECKING:
    from .piecewise_graph import BeamPiecewiseDescriptor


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
    scratch_slots: torch.Tensor
    block_table: torch.Tensor
    max_kvlen: int
    graph: object = None
    output: torch.Tensor | None = None
    compact: torch.Tensor | None = None
    capturing: bool = False
    tasks: list = field(default_factory=list)
    workspaces: dict = field(default_factory=dict)
    lses: dict = field(default_factory=dict)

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
        else:
            operation(**args)

    def update(self, stream, q_ends, kv_lens, block_table):
        import torch_npu

        serving = torch.npu.current_stream()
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
                torch_npu.npu_fused_infer_attention_score_v2.out(**runtime)
                torch.npu.graph_task_update_end(stream)
        serving.wait_stream(stream)


@dataclass
class DecodeGraph:
    ids: torch.Tensor
    positions: torch.Tensor
    metadata: BeamDecodeMetadata
    suffix_bank: PackedSuffixKV
    graph: object = None
    output: torch.Tensor | None = None


@dataclass
class PiecewiseDecode:
    descriptor: BeamPiecewiseDescriptor
    ids: torch.Tensor
    positions: torch.Tensor


@contextmanager
def super_kernel_scope(enabled):
    if not enabled:
        yield
        return
    begin = getattr(torch.npu, "super_kernel_scope_begin", None)
    end = getattr(torch.npu, "super_kernel_scope_end", None)
    if not callable(begin) or not callable(end):
        raise RuntimeError("The current TorchNPU runtime does not provide SuperKernel capture")
    begin("full_model")
    try:
        yield
    finally:
        end("full_model")


class AscendGraphManager:
    """Startup capture, runtime replay-only, with exact Beam geometry."""

    def __init__(self, runner, gr, options):
        self.runner = runner
        self.device = runner.device
        self.gr = gr
        self.options = options
        config = runner.vllm_config
        max_context = config.model_config.max_model_len
        scheduler = config.scheduler_config
        max_tokens = scheduler.max_num_batched_tokens
        self.max_batch = min(max(gr.deployment.beam_batch_sizes), scheduler.max_num_seqs)
        self.max_kvlen = min(max_context, gr.deployment.prefill_kv_bound or max_context)
        self.steps = max(0, gr.beam_max_decode_steps - 1)
        self.piecewise_shape = self._piecewise_shape(config)
        self.piecewise: PiecewiseDecode | None = None
        widths = set(options.get("decode_graph_widths") or ())
        if gr.beam_graph_active:
            widths.add(gr.beam_max_width)
        self.decode_shapes = tuple(
            (batch, width)
            for batch in reversed(gr.deployment.beam_batch_sizes)
            for width in sorted(widths, reverse=True)
            if gr.beam_graph_active
            and self.steps
            and batch <= self.max_batch
            and batch * width <= max_tokens
        )
        if gr.deployment.prefill_graph_enabled:
            from vllm_gr.v1.worker.prefill_graph_common import get_default_buckets

            limit = min(max_tokens, max_context)
            self.buckets = tuple(
                sorted({min(value, limit) for value in get_default_buckets(config)})
            )
        else:
            self.buckets = ()
        self.bsnd_specs = parse_bsnd_specs(options.get("bsnd_capture_specs", ""), self.buckets)
        self.cols = (max_context + 127) // 128
        # ScatterPaKvCache requires unique, nonnegative slots. Extra pages
        # are private to graph padding and never visible to the scheduler.
        self.extra_blocks = (max(self.buckets) + 127) // 128 + self.max_batch if self.buckets else 0
        self.decode = {}
        self.prefill = {}
        self.pool = None
        self.capture_stream = None
        self.update_stream = None
        self.replays = {"decode": 0, "TND": 0, "BSND": 0}
        if self.piecewise_shape is not None:
            self.replays["piecewise_decode"] = 0
        self.misses = 0
        self.captured = False
        self._task_update_error = None
        self._static_kernel_initialized = False

    def _piecewise_shape(self, config):
        compilation = getattr(config, "compilation_config", None)
        mode = getattr(compilation, "cudagraph_mode", None)
        if (
            self.gr.beam_graph_active
            or not self.steps
            or compilation is None
            or mode is None
            or not mode.has_piecewise_cudagraphs()
            or not compilation.is_attention_compiled_piecewise()
            or getattr(config, "lora_config", None) is not None
            or getattr(config, "speculative_config", None) is not None
        ):
            return None
        from vllm_gr.ops.sliced_logits import uses_direct_qwen_logits

        batch, width = self.gr.beam_graph_batch_size, self.gr.beam_max_width
        if (
            width is None
            or batch > self.max_batch
            or batch * width > config.scheduler_config.max_num_batched_tokens
            or batch * width not in (compilation.cudagraph_capture_sizes or ())
            or not uses_direct_qwen_logits(self.runner.get_model())
        ):
            return None
        return batch, width

    def reserved_bytes(self, specs):
        scratch = self.extra_blocks * sum(spec.page_size_bytes for spec in specs.values())
        if not self.decode_shapes:
            return scratch + self._profile_piecewise_bytes(specs)
        rows = sum(b * w for b, w in self.decode_shapes)
        return scratch + sum(
            2
            * rows
            * self.steps
            * spec.num_kv_heads
            * spec.head_size
            * torch.empty((), dtype=spec.dtype).element_size()
            for spec in specs.values()
        )

    @torch.inference_mode()
    def _profile_piecewise_bytes(self, specs):
        if self.piecewise_shape is None:
            return 0
        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

        from .kv_cache import PagedKVCache

        assert self.runner.kv_cache is None and self.piecewise is None
        config = KVCacheConfig(0, [], [KVCacheGroupSpec(list(specs), next(iter(specs.values())))])
        cache = PagedKVCache(config, self.device, extra_blocks=1)
        layers = self.runner.vllm_config.compilation_config.static_forward_context
        previous = {name: layers[name].kv_cache for name in cache.caches}
        try:
            self.runner.kv_cache = cache
            for name, tensor in cache.caches.items():
                layers[name].bind_kv_cache(tensor)
            torch.npu.empty_cache()
            before = torch.npu.mem_get_info(self.device)[0]
            self.pool = torch.npu.graph_pool_handle()
            self._capture_piecewise_decode()
            self.runner.synchronize()
            return max(0, before - torch.npu.mem_get_info(self.device)[0])
        finally:
            try:
                self.close()
            finally:
                self.runner.kv_cache = None
                for name, tensor in previous.items():
                    layers[name].bind_kv_cache(tensor)
                del cache
                torch.npu.empty_cache()

    @torch.inference_mode()
    def capture_startup(self):
        if self.captured:
            return bool(self.decode or self.prefill or self.piecewise)
        if not self.decode_shapes and not self.buckets and self.piecewise_shape is None:
            self.captured = True
            return False
        self.pool = torch.npu.graph_pool_handle()
        self.capture_stream = torch.npu.Stream(device=self.device)
        self.update_stream = torch.npu.Stream(device=self.device)
        for batch, width in self.decode_shapes:
            self._capture_decode(batch, width)
        self._capture_piecewise_decode()
        for total, batch in self.bsnd_specs:
            self._capture_prefill("BSND", total, batch)
        for total in reversed(self.buckets):
            if (total + self.max_batch - 1) // self.max_batch <= self.max_kvlen:
                self._capture_prefill("TND", total, min(total, self.max_batch))
        self.captured = True
        return bool(self.decode or self.prefill or self.piecewise)

    def _capture_piecewise_decode(self):
        if self.piecewise_shape is None:
            return
        from .piecewise_graph import BeamPiecewiseDescriptor, capture_piecewise

        batch, width = self.piecewise_shape
        rows = batch * width
        cache = self.runner.kv_cache
        bank = PackedSuffixKV.from_cache(cache.caches, batch, width, 1, self.device)
        prefix = min(cache.block_size, self.max_kvlen)
        metadata = BeamDecodeMetadata(
            torch.zeros((batch, 1), dtype=torch.int32, device=self.device),
            torch.full((batch,), prefix, dtype=torch.int32, device=self.device),
            bank.caches,
            0,
        )
        entry = PiecewiseDecode(
            BeamPiecewiseDescriptor(rows),
            torch.zeros(rows, dtype=torch.long, device=self.device),
            torch.full((rows,), prefix, dtype=torch.long, device=self.device),
        )
        self.runner._forward_hidden(entry.ids, entry.positions, metadata, compile_only=True)
        self.runner.synchronize()
        with capture_piecewise(entry.descriptor, self.pool):
            self.runner._forward_hidden(
                entry.ids, entry.positions, metadata, piecewise=entry.descriptor
            )
        self.runner.synchronize()
        self.piecewise = entry

    def _capture(self, entry, metadata: AscendAttentionMetadata | BeamDecodeMetadata):
        assert self.capture_stream is not None
        serving = torch.npu.current_stream()
        self.capture_stream.wait_stream(serving)
        with torch.npu.stream(self.capture_stream):
            self._warm_capture(entry, metadata)
            self.capture_stream.synchronize()
            entry.graph = torch.npu.NPUGraph()
            super_kernel = self.options.get("enable_super_kernel", False)
            if super_kernel and not callable(getattr(entry.graph, "super_kernel_optimize", None)):
                raise RuntimeError(
                    "The current TorchNPU runtime does not provide SuperKernel optimization"
                )
            if isinstance(entry, PrefillGraph):
                entry.capturing = True
            try:
                with torch.npu.graph(entry.graph, pool=self.pool, stream=self.capture_stream):
                    with super_kernel_scope(super_kernel):
                        entry.output = self.runner._forward_hidden(
                            entry.ids, entry.positions, metadata
                        )
                if super_kernel:
                    from .compilation import SUPER_KERNEL_OPTIONS

                    entry.graph.super_kernel_optimize(optimize_options=SUPER_KERNEL_OPTIONS)
            finally:
                if isinstance(entry, PrefillGraph):
                    entry.capturing = False
        serving.wait_stream(self.capture_stream)
        self.runner.synchronize()

    def _warm_capture(self, entry, metadata):
        def forward():
            self.runner._forward_hidden(entry.ids, entry.positions, metadata)

        if not self.options.get("enable_static_kernel", False):
            for _ in range(2):
                forward()
            return

        from vllm.config import CompilationMode, CUDAGraphMode

        compilation = self.runner.vllm_config.compilation_config
        compiled = (
            compilation.mode == CompilationMode.VLLM_COMPILE
            and compilation.cudagraph_mode != CUDAGraphMode.PIECEWISE
        )
        if compiled:
            for _ in range(2):
                forward()
            return

        import os

        from vllm import envs

        from .compilation import SUPER_KERNEL_OPTIONS

        os.environ.setdefault("LOCAL_WORLD_SIZE", "1")
        from npugraph_ex._acl_concrete_graph import static_kernel

        if not getattr(static_kernel, "_use_process_isolation", False):
            raise RuntimeError("Static Kernel requires the isolated TorchNPU compilation runtime")
        collected = False

        def collect():
            nonlocal collected
            forward()
            self.runner.synchronize()
            collected = True

        self._static_kernel_initialized = True
        static_kernel.compile_static_kernel(
            collect,
            config={
                "force_eager": True,
                "static_kernel_compile": True,
                "super_kernel_optimize": self.options.get("enable_super_kernel", False),
                "super_kernel_optimize_options": SUPER_KERNEL_OPTIONS,
                "disable_static_kernel_compile_cache": envs.VLLM_DISABLE_COMPILE_CACHE,
            },
        )
        if not collected:
            forward()

    def _capture_decode(self, batch, width):
        cache = self.runner.kv_cache
        rows = batch * width
        bank = PackedSuffixKV.from_cache(cache.caches, batch, width, self.steps, self.device)
        table = torch.zeros((batch, self.cols), dtype=torch.int32, device=self.device)
        prefix = max(1, min(1024, self.runner.vllm_config.model_config.max_model_len - self.steps))
        lengths = torch.full((batch,), prefix, dtype=torch.int32, device=self.device)
        step = torch.ones(1, dtype=torch.int32, device=self.device)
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
        self._capture(entry, metadata)
        self.decode[(batch, width)] = entry

    def _capture_prefill(self, layout, total, batch):
        cache = self.runner.kv_cache
        scratch_base = cache.num_blocks * cache.block_size
        scratch_slots = torch.arange(
            scratch_base, scratch_base + total, dtype=torch.int32, device=self.device
        )
        table = torch.zeros((self.max_batch, self.cols), dtype=torch.int32, device=self.device)
        entry = PrefillGraph(
            layout,
            total,
            batch,
            torch.zeros(total, dtype=torch.long, device=self.device),
            torch.zeros(total, dtype=torch.long, device=self.device),
            scratch_slots.clone(),
            scratch_slots,
            table,
            self.max_kvlen,
        )
        lengths = [total // batch + (i < total % batch) for i in range(batch)]
        starts = [0]
        for length in lengths:
            starts.append(starts[-1] + length)
        if layout == "TND":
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
        self._capture(entry, metadata)
        if layout == "BSND":
            entry.compact = torch.empty_like(entry.output)
        self.prefill[(layout, total, batch if layout == "BSND" else 0)] = entry

    @torch.inference_mode()
    def replay(
        self, ids, positions, metadata, *, user_kv_prefill_tokens=None, require_full_decode=False
    ):
        if self._task_update_error is not None:
            raise RuntimeError(
                "ACL Graph task update failed; restart the worker"
            ) from self._task_update_error
        if isinstance(metadata, BeamDecodeMetadata):
            if require_full_decode and metadata.prefix_lens.numel() != 1:
                return None
            if not require_full_decode and self.piecewise is not None:
                batch = metadata.prefix_lens.numel()
                if self.piecewise_shape == (batch, ids.numel() // batch):
                    entry = self.piecewise
                    entry.ids.copy_(ids)
                    entry.positions.copy_(positions)
                    hidden = self.runner._forward_hidden(
                        entry.ids, entry.positions, metadata, piecewise=entry.descriptor
                    )
                    self.replays["piecewise_decode"] += 1
                    return hidden
            return self._replay_decode(ids, positions, metadata)
        return self._replay_prefill(
            ids, positions, metadata, user_kv_prefill_tokens=user_kv_prefill_tokens
        )

    def decode_bank(self, batch, width, steps):
        entry = self.decode.get((batch, width))
        if entry is not None and entry.suffix_bank.steps == steps:
            return entry.suffix_bank
        return None

    def _replay_decode(self, ids, positions, metadata):
        batch = metadata.prefix_lens.shape[0]
        width = ids.numel() // batch
        entry = self.decode.get((batch, width))
        if (
            entry is None
            or metadata.suffix_caches is not entry.suffix_bank.caches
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
        target.step_tensor.fill_(metadata.decode_step + 1)
        # The active Beam bank is already bound to the captured addresses.
        # XAttention writes the current slot directly; no KV staging is needed.
        entry.graph.replay()
        self.replays["decode"] += 1
        return entry.output

    def _replay_prefill(self, ids, positions, metadata, *, user_kv_prefill_tokens=None):
        if metadata.block_table is None or metadata.slot_mapping is None:
            return None
        starts = metadata.query_start_loc
        counts = [y - x for x, y in zip(starts, starts[1:])]
        batch = len(counts)
        total = ids.numel()
        if user_kv_prefill_tokens is not None:
            cache = self.runner.kv_cache
            pages = (user_kv_prefill_tokens + cache.block_size - 1) // cache.block_size
            if (
                tuple(starts) != (0, total)
                or tuple(metadata.seq_lens) != (user_kv_prefill_tokens,)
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
                    if entry is not None:
                        return self._replay_bsnd(entry, ids, positions, metadata, counts)
        buckets = (total,) if user_kv_prefill_tokens is not None else self.buckets
        for bucket in buckets:
            if bucket < total:
                continue
            entry = self.prefill.get(("TND", bucket, 0))
            if entry is None or batch > self.max_batch:
                continue
            q_ends, kv_lens = padded_tnd_lengths(starts, metadata.seq_lens, bucket)
            if max(kv_lens) > self.max_kvlen or metadata.block_table.shape[1] > self.cols:
                continue
            if total < bucket:
                entry.ids[total:].zero_()
                entry.positions[total:].zero_()
                entry.slots[total:].copy_(entry.scratch_slots[total:])
            entry.ids[:total].copy_(ids)
            entry.positions[:total].copy_(positions)
            entry.slots[:total].copy_(metadata.slot_mapping)
            table = entry.block_table[:batch]
            cols = metadata.block_table.shape[1]
            table[:, :cols].copy_(metadata.block_table)
            if cols < self.cols:
                table[:, cols:].zero_()
            cache = self.runner.kv_cache
            old_pages = (metadata.seq_lens[-1] + cache.block_size - 1) // cache.block_size
            new_pages = (kv_lens[-1] + cache.block_size - 1) // cache.block_size
            if new_pages > old_pages:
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
            except Exception as error:
                # A partially updated task sequence cannot safely fall back or replay.
                self._task_update_error = error
                raise
            entry.graph.replay()
            self.replays["TND"] += 1
            return entry.output[:total]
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
            return entry.output
        entry.ids.zero_()
        entry.positions.zero_()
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
        return entry.compact[:offset]

    def status(self):
        status = {
            "mode": "acl_graph" if self.decode or self.prefill or self.piecewise else "eager",
            "decode_shapes": sorted(self.decode),
            "decode_mode": "xllm",
            "prefill_shapes": sorted(self.prefill),
            "max_kvlen": self.max_kvlen,
            "replays": dict(self.replays),
            "misses": self.misses,
        }
        if self.piecewise is not None:
            from .piecewise_graph import (
                piecewise_capture_count,
                piecewise_fragment_replays,
            )

            status.update(
                piecewise_decode_shape=self.piecewise_shape,
                piecewise_fragments=piecewise_capture_count(self.piecewise.descriptor),
                piecewise_fragment_replays=piecewise_fragment_replays(self.piecewise.descriptor),
            )
        return status

    def close(self):
        if self.piecewise is not None:
            from .piecewise_graph import release_piecewise

            release_piecewise(self.piecewise.descriptor)
            self.piecewise = None
        if self.decode or self.prefill:
            self.runner.synchronize()
            for entry in (*self.decode.values(), *self.prefill.values()):
                entry.graph.reset()
        self.decode.clear()
        self.prefill.clear()
        self.pool = self.capture_stream = self.update_stream = None
        self.captured = False
        if self._static_kernel_initialized:
            from npugraph_ex._acl_concrete_graph.static_kernel import (
                uninstall_static_kernel,
            )

            uninstall_static_kernel()
            self._static_kernel_initialized = False
