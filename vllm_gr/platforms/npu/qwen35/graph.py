# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exact-shape ACL graphs for single-request Qwen3.5 Beam sessions."""

from __future__ import annotations

import torch

from ..acl_graph import AscendGraphManager, DecodeGraph, PrefillGraph
from ..attention import BeamDecodeMetadata
from ..beam_state import PackedSuffixKV
from .attention import DECODE_MODE
from .config import MAX_DELTA_DECODE_STEPS, graph_input_widths, graph_widths
from .conv_layout import COMPACT_CONV_WIDTHS, DENSE_PLANE_DIM

_PREFILL = -1


def _use_dense_conv(width, layers):
    """Limit the compact convolution path to validated Dense Beam shapes."""
    return width in COMPACT_CONV_WIDTHS and all(
        getattr(layer, "direct_prefill", False)
        and layer.key_dim == layer.value_dim == DENSE_PLANE_DIM
        for layer in layers
    )


class Qwen35Graphs(AscendGraphManager):
    """Keep a separate graph and a stable GDN state bank for each stage."""

    owns_gdn_state = True

    def __init__(self, runner, gr, options):
        super().__init__(runner, gr, options)
        model = runner.get_model()
        self.layers = model.gdn_layers
        if len(self.buckets) != 1 or self.bsnd_specs:
            raise ValueError("Qwen3.5 requires one exact TND bucket")
        widths = graph_widths(gr)
        self.dynamic_beam = len(set(widths)) > 1
        config = runner.vllm_config
        self.input_widths = graph_input_widths(
            widths, config.scheduler_config.max_num_batched_tokens
        )
        if self.batch_sizes != (1,) or not gr.beam_graph_active:
            raise ValueError("Qwen3.5 requires batch 1 and active Beam graphs")
        if self.dynamic_beam:
            if model.delta_decode is None or not all(
                layer.key_dim == layer.value_dim == DENSE_PLANE_DIM for layer in self.layers
            ):
                raise ValueError("Dynamic Qwen3.5 graphs require Dense incremental GDN")
            # Capture in execution order. The final selection produces no Decode input.
            self.decode_shapes = tuple((1, w) for w in dict.fromkeys(self.input_widths))
        elif self.decode_shapes != ((1, widths[0]),):
            raise ValueError("Qwen3.5 requires a fixed Beam width")
        if self.steps != MAX_DELTA_DECODE_STEPS or not self.layers:
            raise ValueError("Qwen3.5 requires GDN layers and two Decode stages")
        self.prompt_len = self.buckets[0]
        self.width = max(widths)
        self.incremental_gdn = model.delta_decode is not None
        self.compact_conv = (
            self.incremental_gdn
            and not self.dynamic_beam
            and _use_dense_conv(self.width, self.layers)
        )
        self.prefill_z_overlap = all(layer.prefill_z is not None for layer in self.layers)
        pc = config.parallel_config
        ranks = (pc.tensor_parallel_size, pc.pipeline_parallel_size)
        if ranks != (1, 1) or config.quant_config is not None:
            raise ValueError("Qwen3.5 graphs require unquantized single-rank execution")
        page = config.cache_config.block_size
        self.prompt_pages = (self.prompt_len + page - 1) // page
        self.per_step = [0] * self.steps
        self.expect = _PREFILL
        self._states: dict[int, tuple] = {}
        self._parents: dict[int, torch.Tensor] = {}
        self._terminal_conv_scratch: torch.Tensor | None = None
        self._parent_rows: torch.Tensor | None = None
        self._capture_stats: dict[str, dict[str, int]] = {}

    def startup_plan_factors(self) -> dict[str, object]:
        return {
            **super().startup_plan_factors(),
            "gqa_profile": "torch",
            "decode_input_widths": self.input_widths,
            "dynamic_beam": self.dynamic_beam,
            "incremental_gdn": self.incremental_gdn,
            "terminal_conv_scratch": self.incremental_gdn and not self.compact_conv,
            "compact_conv": self.compact_conv,
            "prefill_z_overlap": self.prefill_z_overlap,
        }

    def reset_session(self) -> None:
        """Release request bindings after the caller has fenced the stream."""
        self.expect = _PREFILL
        self.runner.get_model().clear_gdn_state()

    def _reset_graphs(self):
        # The base manager synchronizes first, including on capture failure.
        try:
            super()._reset_graphs()
        finally:
            self._terminal_conv_scratch = None
            self._parent_rows = None
            self.reset_session()
            self._states.clear()
            self._parents.clear()
            self._capture_stats.clear()

    def _warm_capture(self, forward):
        # A warm forward would otherwise make its output the next input.
        sources = [(layer.state, layer.parents) for layer in self.layers]

        def warm():
            try:
                return forward()
            finally:
                for layer, (state, parents) in zip(self.layers, sources, strict=True):
                    layer.state, layer.parents = state, parents

        super()._warm_capture(warm)

    def _capture(self, entry, metadata):
        prefill = isinstance(entry, PrefillGraph)
        step = _PREFILL if prefill else metadata.decode_step
        if prefill:
            self.reset_session()
        else:
            for layer, state in zip(self.layers, self._states[step - 1], strict=True):
                layer.state, layer.parents = state, self._parents[step]

        def counts():
            return {
                "delta_calls": sum(getattr(m, "delta_calls", 0) for m in self.layers),
                "z_overlap_calls": sum(getattr(m, "z_overlap_calls", 0) for m in self.layers),
                "native_conv_calls": sum(getattr(m, "native_conv_calls", 0) for m in self.layers),
                "conv_scratch_calls": sum(getattr(m, "conv_scratch_calls", 0) for m in self.layers),
                "direct_conv_calls": sum(getattr(m, "direct_conv_calls", 0) for m in self.layers),
                "native_fia_calls": getattr(metadata, "native_fia_calls", 0),
                "layout_calls": sum(getattr(m, "layout_calls", 0) for m in self.layers),
            }

        before = counts()
        terminal = self.incremental_gdn and step == self.steps - 1
        compact = self.compact_conv and not prefill
        if (compact or self.dynamic_beam) and step == 0:
            self._parent_rows = torch.arange(
                self.input_widths[0], device=self.device, dtype=torch.long
            )
        elif terminal and not compact:
            history = self._states[step - 1][0][0]
            # A parent's window can feed multiple children. Size the writable
            # scratch for this stage, never for the previous stage's parents.
            self._terminal_conv_scratch = history.new_empty(
                (self.input_widths[step], *history.shape[1:])
            )
        try:
            if not prefill and self.incremental_gdn:
                for index, layer in enumerate(self.layers):
                    layer.delta_step = step
                    if terminal and not compact:
                        layer.terminal_conv_scratch = self._terminal_conv_scratch
                    if compact:
                        layer.conv_prompt = self._states[_PREFILL][index][0]
            super()._capture(entry, metadata)
        finally:
            for layer in self.layers:
                layer.delta_step = None
                layer.terminal_conv_scratch = None
                layer.conv_prompt = None
        if not entry.ready:
            raise RuntimeError("Qwen3.5 graph capture is incomplete")
        if prefill and entry.output.size(0) != self.prompt_len:
            raise RuntimeError("Unexpected Qwen3.5 Prefill graph output length")

        # Counters include warmup and recording. Replay counts are separate.
        stage = "prefill" if prefill else f"decode{step}"
        stats = {key: value - before[key] for key, value in counts().items()}
        stats["gdn_layers"] = len(self.layers)
        if not stats["native_fia_calls"]:
            raise RuntimeError(f"Missing native Qwen3.5 operations in {stage}")
        if compact:
            if (
                stats["direct_conv_calls"] < len(self.layers)
                or stats["direct_conv_calls"] != stats["delta_calls"]
                or stats["native_conv_calls"]
                or stats["conv_scratch_calls"]
            ):
                raise RuntimeError("Incomplete Qwen3.5 direct convolution capture")
        elif not stats["native_conv_calls"]:
            raise RuntimeError(f"Missing native Qwen3.5 operations in {stage}")
        outputs = tuple(layer.state for layer in self.layers)
        if terminal and not compact:
            scratch = self._terminal_conv_scratch
            if scratch is None or stats["conv_scratch_calls"] != stats["native_conv_calls"]:
                raise RuntimeError("Incomplete Qwen3.5 convolution scratch capture")
            stats.update(conv_scratch_bytes=scratch.nbytes, conv_scratch_layers=len(self.layers))
        if terminal:
            if any(state is not None for state in outputs):
                raise RuntimeError("Unexpected terminal Qwen3.5 state")
        elif any(state is None for state in outputs):
            raise RuntimeError("Missing captured recurrent state")
        elif compact:
            records = [state[0] for state in outputs]
            if any(
                t.shape != (self.width, 2 * layer.key_dim + layer.value_dim)
                or not t.is_contiguous()
                or t.untyped_storage().nbytes() != t.nbytes
                for t, layer in zip(records, self.layers, strict=True)
            ):
                raise RuntimeError("Invalid compact Qwen3.5 convolution record")
            stats["conv_record_bytes"] = sum(t.nbytes for t in records)
        if self.dynamic_beam and not prefill:
            width = self.input_widths[step]
            if entry.output.size(0) != width or entry.suffix_bank.beam_width != width:
                raise RuntimeError("Unexpected Qwen3.5 graph output or suffix width")
            if not terminal and any(
                history.size(0) != width
                or delta.key.size(0) != width
                or delta.update.size(0) != width
                or delta.log_decay.size(0) != width
                for history, delta in outputs
            ):
                raise RuntimeError("Unexpected Qwen3.5 parent state width")
            stats.update(
                input_rows=width,
                suffix_rows=entry.suffix_bank.beam_width,
                parent_rows=1 if step == 0 else self.input_widths[step - 1],
            )
        self._capture_stats[stage] = stats
        self._states[step] = outputs
        entry.graph.replay()
        self.runner.synchronize()

    def _capture_graphs(self):
        # Submit cross-stream events before the side stream allocates
        # intermediates. Later graph captures empty the non-graph cache.
        self.capture_stream = torch.npu.SyncLaunchStream(device=self.device)
        # Consecutive graphs read their predecessor's outputs. Reusing a
        # single allocator pool would permit writes over those live tensors.
        self.pool = torch.npu.graph_pool_handle()
        self._capture_prefill("TND", self.prompt_len, 1)
        prompt = self.prefill[("TND", self.prompt_len, 0)]
        cache = self.runner.kv_cache
        banks = {}
        for step, width in enumerate(self.input_widths):
            if width not in banks:
                banks[width] = PackedSuffixKV.from_cache(
                    cache.caches, 1, width, self.steps, self.device
                )
            bank = banks[width]
            self.pool = torch.npu.graph_pool_handle()
            lengths = torch.full((1,), self.prompt_len, dtype=torch.int32, device=self.device)
            meta = BeamDecodeMetadata(
                prompt.block_table.clone(),
                lengths,
                bank.caches,
                step,
                fixed_prefix=self.prompt_len,
                kv_cache_profiling=cache.num_blocks == 0,
            )
            ids = torch.zeros(width, dtype=torch.long, device=self.device)
            positions = torch.full_like(ids, self.prompt_len + step)
            entry = DecodeGraph(ids, positions, meta, bank)
            self.decode[1, width, step] = entry
            self._parents[step] = torch.zeros_like(ids)
            self._capture(entry, meta)
        self.reset_session()
        for bank in banks.values():
            bank.reset()

    def decode_bank(self, batch, width, steps):
        if batch != 1 or width not in self.input_widths or steps != self.steps:
            raise ValueError(f"Wrong suffix shape {(batch, width, steps)}")
        if not self.captured:
            raise RuntimeError("Qwen3.5 graph capture is incomplete")
        # Identical widths share a bank. A width change provides a separate
        # destination for the runner's existing parent-based suffix reorder.
        return self.decode[(batch, width, self.input_widths.index(width))].suffix_bank

    @torch.inference_mode()
    def replay(
        self, ids, positions, metadata, *, user_kv_prefill_tokens=None, require_full_decode=False
    ):
        if not self.captured:
            raise RuntimeError("Qwen3.5 graph capture is incomplete")
        if user_kv_prefill_tokens is not None or require_full_decode:
            raise ValueError("Qwen3.5 fixed graph does not admit User KV")
        decode = isinstance(metadata, BeamDecodeMetadata)
        step = metadata.decode_step if decode else _PREFILL
        if self.expect != step or (decode and not 0 <= step < self.steps):
            raise RuntimeError(f"Expected step {self.expect}, received {step}")
        # FIA reads a fixed prefix. Reject short tables before copying anything
        # so that a previous session's page IDs can never fill a missing tail.
        blocks = metadata.block_table
        if (
            blocks is None
            or blocks.ndim != 2
            or blocks.size(0) != 1
            or not self.prompt_pages <= blocks.size(1) <= self.cols
        ):
            raise ValueError("Invalid Qwen3.5 graph prefix table")
        # copy_ broadcasts singleton tensors. Reject them before mutating a graph.
        if positions.shape != ids.shape:
            raise ValueError("Invalid Qwen3.5 graph positions")
        if decode:
            width = self.input_widths[step]
            entry = self.decode[(1, width, step)]
            parents = self.layers[0].parents
            if (
                ids.shape != entry.ids.shape
                or metadata.fixed_prefix != self.prompt_len
                or metadata.prefix_lens.shape != entry.metadata.prefix_lens.shape
                or metadata.suffix_caches is not entry.suffix_bank.caches
                or parents is None
                or parents.shape != (width,)
                or parents.dtype != torch.long
                or parents.device != entry.ids.device
            ):
                raise RuntimeError("Unexpected decode geometry or missing parents")
            if self.compact_conv or self.dynamic_beam:
                # Check once per step in place of the old per-layer history gather.
                # D1 has one prompt parent. D2 has one D1 record per beam.
                assert self._parent_rows is not None
                rows = self._parent_rows[:1] if step == 0 else self._parent_rows
                torch.index_select(rows, 0, parents, out=self._parents[step])
            else:
                self._parents[step].copy_(parents)
            table = entry.metadata.block_table
            entry.metadata.prefix_lens.copy_(metadata.prefix_lens)
        else:
            entry = self.prefill[("TND", self.prompt_len, 0)]
            if metadata.seq_lens != (self.prompt_len,) or ids.shape != entry.ids.shape:
                raise RuntimeError(f"Fixed graph requires exactly {self.prompt_len} tokens")
            if metadata.slot_mapping is None or metadata.slot_mapping.shape != entry.slots.shape:
                raise ValueError("Invalid Qwen3.5 graph slot mapping")
            entry.slots.copy_(metadata.slot_mapping)
            table = entry.block_table
        table[:, : self.prompt_pages].copy_(blocks[:, : self.prompt_pages])
        entry.ids.copy_(ids)
        entry.positions.copy_(positions)
        entry.graph.replay()
        self.replays["decode" if decode else "TND"] += 1
        if decode:
            self.per_step[step] += 1
        else:
            self.last_prefill_replay = ("TND", self.prompt_len)
        self.expect = _PREFILL if step == self.steps - 1 else step + 1
        for layer, state in zip(self.layers, self._states[step], strict=True):
            layer.state, layer.parents = state, None
        return entry.output

    def status(self):
        status = super().status()
        # A failed fence can retain every entry, even after the final probe fails.
        # Only capture_startup publishes the whole chain for serving.
        if not self.captured:
            status.update(
                mode="eager", prefill_shapes=[], gr_prefill_captures=[], gr_prefill_kv_bounds={}
            )
        stats = self._capture_stats if self.captured else {}
        status.update(
            decode_shapes=list(self.decode_shapes) if self.captured else [],
            step_replays=list(self.per_step),
            decode_input_widths=list(self.input_widths),
            dynamic_beam=self.dynamic_beam,
            decode_mode=DECODE_MODE,
            incremental_gdn=self.incremental_gdn,
            next_step=self.expect,
            capture_stats={stage: dict(counts) for stage, counts in stats.items()},
        )
        return status
