# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exact-shape ACL graphs for single-request Qwen3.5 Beam sessions."""

from __future__ import annotations

import torch

from ..acl_graph import AscendGraphManager, DecodeGraph, PrefillGraph
from ..attention import BeamDecodeMetadata
from ..beam_state import PackedSuffixKV
from .attention import DECODE_MODE, PrefillTailLayer

_PREFILL = -1


class Qwen35Graphs(AscendGraphManager):
    """Keep a separate graph and a stable GDN state bank for each stage."""

    owns_gdn_state = True

    def __init__(self, runner, gr, options):
        super().__init__(runner, gr, options)
        model = runner.get_model()
        self.layers = model.gdn_layers
        if len(self.buckets) != 1 or self.bsnd_specs:
            raise ValueError("Qwen3.5 requires one exact TND bucket")
        if len(self.decode_shapes) != 1 or self.decode_shapes[0][0] != 1:
            raise ValueError("Qwen3.5 requires batch 1 and a fixed Beam width")
        if self.steps != 2 or not self.layers:
            raise ValueError("Qwen3.5 requires GDN layers and two Decode stages")
        self.prompt_len = self.buckets[0]
        self.width = self.decode_shapes[0][1]
        # Only the fixed two-Decode graph can discard the final recurrent state.
        self.incremental_gdn = self.width == 128 and all(
            (layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim)
            == (16, 32, 128, 128)
            for layer in self.layers
        )
        config = runner.vllm_config
        pc = config.parallel_config
        ranks = (pc.tensor_parallel_size, pc.pipeline_parallel_size)
        if ranks != (1, 1) or config.quant_config is not None:
            raise ValueError("Qwen3.5 graphs require unquantized single-rank execution")
        # One page covers the final query tile. Short prompts keep the original layer.
        page = config.cache_config.block_size
        use_tail = self.prompt_len > page and PrefillTailLayer.supports(model.model.layers[-1])
        self.prefill_tail = page if use_tail else 0
        self.per_step = [0] * self.steps
        self.expect = _PREFILL
        self._states: dict[int, tuple] = {}
        self._parents: dict[int, torch.Tensor] = {}
        self._capture_stats: dict[str, dict[str, int]] = {}

    def startup_plan_factors(self) -> dict[str, object]:
        return {
            **super().startup_plan_factors(),
            "prefill_tail": self.prefill_tail,
            "incremental_gdn": self.incremental_gdn,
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
        from .moe import _BeamSharedExperts

        prefill = isinstance(entry, PrefillGraph)
        step = _PREFILL if prefill else metadata.decode_step
        if prefill:
            self.reset_session()
        else:
            for layer, state in zip(self.layers, self._states[step - 1], strict=True):
                layer.state, layer.parents = state, self._parents[step]

        model = self.runner.get_model()
        shared = [m for m in model.modules() if isinstance(m, _BeamSharedExperts)]

        def counts():
            return {
                "native_conv_calls": sum(getattr(m, "native_conv_calls", 0) for m in self.layers),
                "native_fia_calls": getattr(metadata, "native_fia_calls", 0),
                "layout_calls": sum(getattr(m, "layout_calls", 0) for m in self.layers),
                "overlap_calls": sum(m.overlap_calls for m in shared),
            }

        before = counts()
        tail = self.prefill_tail if prefill else 0
        if tail:
            layers = model.model.layers
            last = layers[-1]
            metadata.tail_layer = last.self_attn.attn.layer_name
            layers[-1] = PrefillTailLayer(last, tail)
        try:
            if not prefill and self.incremental_gdn:
                for layer in self.layers:
                    layer.delta_step = step
            super()._capture(entry, metadata)
        finally:
            for layer in self.layers:
                layer.delta_step = None
            if tail:
                layers[-1] = last
        if tail and entry.output.size(0) != tail:
            raise RuntimeError("Qwen3.5 tail capture produced an unexpected shape")

        # Counters include warmup and recording. Replay counts are separate.
        stage = "prefill" if prefill else f"decode{step}"
        stats = {key: value - before[key] for key, value in counts().items()}
        stats.update(shared_expert_layers=len(shared), gdn_layers=len(self.layers))
        if not stats["native_conv_calls"] or not stats["native_fia_calls"]:
            raise RuntimeError(f"Missing native Qwen3.5 operations in {stage}")
        self._capture_stats[stage] = stats
        outputs = tuple(layer.state for layer in self.layers)
        if any(state is None for state in outputs):
            raise RuntimeError("Missing captured recurrent state")
        self._states[step] = outputs
        entry.graph.replay()
        self.runner.synchronize()

    def _capture_graphs(self):
        self.capture_stream = torch.npu.Stream(device=self.device)
        # Consecutive graphs read their predecessor's outputs. Reusing a
        # single allocator pool would permit writes over those live tensors.
        self.pool = torch.npu.graph_pool_handle()
        self._capture_prefill("TND", self.prompt_len, 1)
        prompt = self.prefill[("TND", self.prompt_len, 0)]
        cache = self.runner.kv_cache
        bank = PackedSuffixKV.from_cache(cache.caches, 1, self.width, self.steps, self.device)
        for step in range(self.steps):
            self.pool = torch.npu.graph_pool_handle()
            lengths = torch.full((1,), self.prompt_len, dtype=torch.int32, device=self.device)
            meta = BeamDecodeMetadata(prompt.block_table.clone(), lengths, bank.caches, step)
            meta.fixed_prefix = self.prompt_len
            ids = torch.zeros(self.width, dtype=torch.long, device=self.device)
            positions = torch.full_like(ids, self.prompt_len + step)
            entry = DecodeGraph(ids, positions, meta, bank)
            self.decode[1, self.width, step] = entry
            self._parents[step] = torch.zeros_like(ids)
            self._capture(entry, meta)
        self.reset_session()
        bank.reset()

    def decode_bank(self, batch, width, steps):
        if (batch, width, steps) != (1, self.width, self.steps):
            raise ValueError(f"Wrong suffix shape {(batch, width, steps)}")
        return self.decode[(batch, width, 0)].suffix_bank

    @torch.inference_mode()
    def replay(
        self, ids, positions, metadata, *, user_kv_prefill_tokens=None, require_full_decode=False
    ):
        if user_kv_prefill_tokens is not None or require_full_decode:
            raise ValueError("Qwen3.5 fixed graph does not admit User KV")
        decode = isinstance(metadata, BeamDecodeMetadata)
        step = metadata.decode_step if decode else _PREFILL
        if self.expect != step or (decode and not 0 <= step < self.steps):
            raise RuntimeError(f"Expected step {self.expect}, received {step}")
        if decode:
            entry = self.decode[(1, self.width, step)]
            parents = self.layers[0].parents
            if (
                ids.numel() != self.width
                or metadata.suffix_caches is not entry.suffix_bank.caches
                or parents is None
                or parents.shape != (self.width,)
            ):
                raise RuntimeError("Unexpected decode geometry or missing parents")
            self._parents[step].copy_(parents)
            table = entry.metadata.block_table
            entry.metadata.prefix_lens.copy_(metadata.prefix_lens)
        else:
            if metadata.seq_lens != (self.prompt_len,) or ids.numel() != self.prompt_len:
                raise RuntimeError(f"Fixed graph requires exactly {self.prompt_len} tokens")
            entry = self.prefill[("TND", self.prompt_len, 0)]
            entry.slots.copy_(metadata.slot_mapping)
            table = entry.block_table
        table[:, : metadata.block_table.shape[1]].copy_(metadata.block_table)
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
        ready = len(self.decode) == self.steps and all(e.ready for e in self.decode.values())
        status.update(
            decode_shapes=list(self.decode_shapes) if ready else [],
            step_replays=list(self.per_step),
            prefill_tail=self.prefill_tail,
            decode_mode=DECODE_MODE,
            incremental_gdn=self.incremental_gdn,
            next_step=self.expect,
            capture_stats={stage: dict(stats) for stage, stats in self._capture_stats.items()},
        )
        return status
