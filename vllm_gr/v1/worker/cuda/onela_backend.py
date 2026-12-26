# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Request-owned Qwen3.5 GDN snapshots and eager ModelRunner V2 Decode bindings."""

from typing import Any

import torch

from vllm_gr.ops.cuda.onela import UpdateLog, ancestors
from vllm_gr.v1.beam.kv_layout import resolve_qwen35_layout


class OneLALayer:
    """Decode target for the native qwen_gdn_attention_core operator."""

    def __init__(self, layer: Any, indices: torch.Tensor) -> None:
        if (
            layer.activation != "silu"
            or layer.enable_fused_gdn_spec_decode
            or layer.gqa_interleaved_layout
            or layer.beta_scale != 1.0
        ):
            raise ValueError("Unsupported Qwen3.5 GDN projection or gating layout")
        self.layer = layer
        conv, state = layer.kv_cache
        if conv.shape[-1] != 3:
            conv = conv.transpose(-1, -2)
        # Native block zero is reserved. Keep the two independent snapshots
        # in request order, with no references to mutable native slot views.
        torch._assert_async(
            ((indices > 0) & (indices < state.size(0))).all(), "Invalid OneLA Prefill slot"
        )
        self.state = state.index_select(0, indices)
        self.conv = conv.index_select(0, indices)
        self.records: UpdateLog | None = None
        self.pending: tuple[torch.Tensor, torch.Tensor] | None = None

    def prepare(
        self, active: torch.Tensor, history: torch.Tensor, max_tokens: int, capacity: int
    ) -> None:
        if self.records is None:
            # Prefill selects token 1. The final Decode never needs to replay
            # its own update, so only N-2 steps require storage.
            self.records = UpdateLog.allocate(self.state, self.conv, max_tokens - 2, capacity)
        self.pending = active, history

    def _forward_core(
        self, mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor, core_attn_out: torch.Tensor
    ) -> None:
        from vllm_gr.ops.cuda.onela_ordered import ordered_replay

        if self.pending is None or self.records is None:
            raise RuntimeError("OneLA layer called outside its prepared Decode step")
        active, history = self.pending
        layer = self.layer
        ordered_replay(
            self.state,
            self.conv,
            self.records,
            history,
            active,
            mixed_qkv,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            layer.conv1d.weight.squeeze(1),
            layer.conv1d.bias,
            core_attn_out,
        )
        self.pending = None


class OneLABatch:
    """Share each prompt state across branches until the Beam owner drains."""

    def __init__(self, worker: Any, metadata: dict[str, Any] | None, order: torch.Tensor) -> None:
        if metadata is None or order.ndim != 1 or order.numel() == 0:
            raise ValueError("OneLA requires native GDN Prefill metadata and request order")
        self.layout = resolve_qwen35_layout(worker.kv_cache_config.kv_cache_groups)
        layers = worker.compilation_config.static_forward_context
        self.layers: dict[str, OneLALayer] = {}
        for name in self.layout.gdn_layers:
            slots = getattr(metadata.get(name), "non_spec_state_indices_tensor", None)
            if slots is None or slots.ndim != 1 or slots.numel() < order.numel():
                raise ValueError(f"OneLA requires native GDN Prefill slots for {name}")
            indices = slots.index_select(0, order).long()
            self.layers[name] = OneLALayer(layers[name], indices)
        self._previous: list[torch.Tensor] = []
        self._prepared = False
        self._max_tokens: int | None = None

    def prepare(self, owner: Any, step: int, max_tokens: int) -> None:
        if (
            self._prepared
            or step != len(self._previous)
            or step + 1 >= max_tokens
            or self._max_tokens not in (None, max_tokens)
        ):
            raise RuntimeError("OneLA Decode is out of order")
        self._max_tokens = max_tokens
        active = owner.execution_mask.view(len(owner.bindings), -1)
        state = owner.beam.state
        if owner.dynamic is None:
            parents = state.history_parent_ids[owner.state_rows]
        else:
            # DynamicBeamState reorders complete paths with the KV banks.
            # The fixed-width state's history_parent_ids is unused in this mode.
            paths = owner.dynamic.state.parent_history
            if paths is None:
                raise RuntimeError("Missing dynamic OneLA parent history")
            parents = paths.transpose(1, 2)
        history = ancestors(parents, active, self._previous, by_path=owner.dynamic is not None)
        for layer in self.layers.values():
            layer.prepare(active, history, max_tokens, state.beam_width)
        # The runner overwrites the execution mask on the next dispatch.
        self._previous.append(active.clone())
        self._prepared = True

    def bind(self) -> None:
        from vllm.forward_context import get_forward_context

        if not self._prepared:
            raise RuntimeError("OneLA binding requires a prepared Decode step")
        # set_forward_context owns this private mapping for the current
        # eager forward. Keep the model and static_forward_context intact.
        ctx = get_forward_context()
        ctx.no_compile_layers = {**ctx.no_compile_layers, **self.layers}

    def finish(self) -> None:
        if not self._prepared or any(layer.pending is not None for layer in self.layers.values()):
            raise RuntimeError("Incomplete OneLA Decode step")
        self._prepared = False
