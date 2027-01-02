# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Borrow native GDN Prefill slots for one CUDA Beam session."""

from __future__ import annotations

from functools import cached_property
from typing import Any

import torch
from vllm.utils.math_utils import cdiv

from vllm_gr.models.beam_model_spec import BeamModelSpec, GDNLayerSpec
from vllm_gr.ops.cuda.onela_ancestry import resolve_onela_parents
from vllm_gr.ops.cuda.onela_conv import _onela_conv1d_bound
from vllm_gr.ops.cuda.onela_gdn import OneLAHistory, _onela_gdn_decode_bound
from vllm_gr.v1.worker.cuda.gr_inputs import ERROR_DISPATCH_STATE

_WorkspaceView = tuple[torch.Tensor, torch.Tensor, dict[int, OneLAHistory]]


def _history_layout(layer: GDNLayerSpec) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
    """Feature dimensions and dtypes in OneLAHistory field order."""
    hk, hv = layer.num_k_heads, layer.num_v_heads
    k, v = layer.head_k_dim, layer.head_v_dim
    return (
        ((2 * hk * k + hv * v,), torch.bfloat16),
        ((hv,), torch.float32),
        ((hv, v), torch.float32),
        ((hk, k), torch.float32),
    )


class OneLAWorkspace:
    """Model-owned storage shared by successive, fully drained stage owners."""

    def __init__(
        self,
        spec: BeamModelSpec,
        width: int,
        max_tokens: int,
        device: torch.device,
        *,
        batch_sizes: tuple[int, ...],
    ) -> None:
        if not batch_sizes or min(batch_sizes) < 1 or width < 1 or max_tokens < 2:
            raise ValueError("Invalid OneLA workspace capacity")
        max_batch = max(batch_sizes)
        self.max_batch = max_batch
        self.width = width
        self.max_tokens = max_tokens
        self.device = device
        # Prefill selects the first token. The last Decode has no consumers.
        slots = max_tokens - 2
        # A batch advances in lockstep. Parent resolution publishes
        # [current step, writable slots] once for all layers before each forward.
        self._progress = torch.empty(2, dtype=torch.int32, device=device)
        self.written = torch.empty((slots * max_batch, width), dtype=torch.bool, device=device)
        self.paths = torch.empty(slots * max_batch * width, dtype=torch.int32, device=device)
        self.history: dict[int, OneLAHistory] = {}
        for layer in spec.layers:
            if isinstance(layer, GDNLayerSpec):
                self.history[layer.layer_idx] = OneLAHistory(
                    *(
                        torch.empty((slots, max_batch, width, *tail), dtype=dtype, device=device)
                        for tail, dtype in _history_layout(layer)
                    )
                )

        # Native groups are not bound yet. Each group has at least one GDN
        # layer, so this bounds one int32 slot per group and prompt.
        self._prompt_slots = torch.empty(
            len(self.history) * max_batch, dtype=torch.int32, device=device
        )
        # Only storage aliases live here. Native KV bindings, slot contents
        # and Decode progress belong to the current batch.
        self._views = {batch: self._make_view(batch, slots) for batch in batch_sizes}

    # Captured forwards borrow these addresses for the lifetime of the workspace.
    @property
    def progress(self) -> torch.Tensor:
        return self._progress

    @property
    def prompt_slots(self) -> torch.Tensor:
        return self._prompt_slots

    def validate(
        self,
        spec: BeamModelSpec,
        *,
        max_batch: int,
        width: int,
        max_tokens: int,
        device: torch.device,
    ) -> None:
        """Check the model-owned buffers once when binding native KV storage."""
        if (self.max_batch, self.width, self.max_tokens, self.device) != (
            max_batch,
            width,
            max_tokens,
            device,
        ):
            raise ValueError("OneLA workspace capacity or device changed")

        def check(field: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> None:
            if (
                field.device != device
                or field.shape != shape
                or field.dtype != dtype
                or not field.is_contiguous()
            ):
                raise ValueError("Invalid OneLA workspace tensor")

        slots = max_tokens - 2
        check(self.progress, (2,), torch.int32)
        check(self.written, (slots * max_batch, width), torch.bool)
        check(self.paths, (slots * max_batch * width,), torch.int32)
        layers = {x.layer_idx: x for x in spec.layers if isinstance(x, GDNLayerSpec)}
        check(self.prompt_slots, (len(layers) * max_batch,), torch.int32)
        if self.history.keys() != layers.keys():
            raise ValueError("OneLA workspace does not match the GDN layers")
        for idx, layer in layers.items():
            for field, (tail, dtype) in zip(self.history[idx], _history_layout(layer), strict=True):
                check(field, (slots, max_batch, width, *tail), dtype)

    def _make_view(self, batch_size: int, slots: int) -> _WorkspaceView:
        rows = slots * batch_size
        paths = self.paths[: rows * self.width].view(batch_size, self.width, slots)

        def compact(field: torch.Tensor) -> torch.Tensor:
            # A rectangular slice would leave gaps between steps at partial capacity.
            return field.flatten(0, 1)[:rows].unflatten(0, (slots, batch_size))

        history = {
            idx: OneLAHistory(*(compact(field) for field in records))
            for idx, records in self.history.items()
        }
        return self.written[:rows], paths, history

    def view(self, batch_size: int, width: int, max_tokens: int) -> _WorkspaceView:
        """Borrow one prebuilt shape until the owning batch drains."""
        view = self._views.get(batch_size)
        if width != self.width or view is None or not 2 <= max_tokens <= self.max_tokens:
            raise ValueError("OneLA request does not match a preallocated shape")
        return view

    @property
    def device_memory_bytes(self) -> int:
        records = sum(t.nbytes for history in self.history.values() for t in history)
        return (
            records
            + self.written.nbytes
            + self.paths.nbytes
            + self.prompt_slots.nbytes
            + self.progress.nbytes
        )


class OneLALayer:
    """Decode-only target for vLLM's qwen_gdn_attention_core custom op."""

    def __init__(
        self, layer: Any, prompt_slots: torch.Tensor, records: OneLAHistory, progress: torch.Tensor
    ) -> None:
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        self.layer = layer
        self.prompt_slots = prompt_slots
        conv, self.state = layer.kv_cache
        self.conv = conv if is_conv_state_dim_first() else conv.transpose(1, 2)
        self.records = records
        self.progress = progress
        self.pending: tuple[torch.Tensor, torch.Tensor] | None = None

    def _forward_core(
        self, mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor, core_attn_out: torch.Tensor
    ) -> None:
        if self.pending is None:
            raise RuntimeError("OneLA layer has no pending Decode step")
        active, paths = self.pending
        # KV binding validates the native pools and workspace. The batch
        # binds prompt slots once and resolves the active paths once per step.
        # Only projections, weights and output can change at each invocation.
        with torch.accelerator.device_index(self.state.get_device()):
            mixed = _onela_conv1d_bound(
                mixed_qkv,
                self.layer.conv1d.weight.squeeze(1),
                self.layer.conv1d.bias,
                self.conv,
                self.records.raw,
                paths,
                active,
                prompt_slots=self.prompt_slots,
                progress=self.progress,
                append_raw=True,
            )
            _onela_gdn_decode_bound(
                self.state,
                mixed,
                mixed_qkv,
                a,
                b,
                self.layer.A_log,
                self.layer.dt_bias,
                self.records,
                paths,
                active,
                core_attn_out,
                prompt_slots=self.prompt_slots,
                progress=self.progress,
                copy_raw=False,
            )
        self.pending = None


def _group_slots(
    worker: Any, batch: int, requests: list[Any] | None
) -> tuple[list[int], torch.Tensor]:
    """Share a single request-ordered slot row across all layers of a GDN group."""
    from vllm.utils.torch_utils import async_tensor_h2d

    mapping = worker._gr_beam_kv_cache_mapping
    groups = [i for i in range(len(mapping.groups)) if i != mapping.full_attention_group_id]
    storage: OneLAWorkspace = worker._gr_onela_workspace
    table = storage.prompt_slots[: len(groups) * batch].view(len(groups), batch)
    if requests is None:
        # Startup has no native prompt. Every lane is masked before the
        # forward and the real Prefill overwrites the whole table.
        table.zero_()
    else:
        rows = []
        for group in groups:
            ids = [r.block_ids[group] for r in requests]
            # Prefix caching keeps null blocks before the prompt's final state.
            block_size = mapping.groups[group].block_size
            if any(
                len(row) not in (1, cdiv(r.prompt_len, block_size))
                for r, row in zip(requests, ids, strict=True)
            ):
                raise ValueError("OneLA requires one final native slot per prompt and GDN group")
            slots = [row[-1] for row in ids]
            if any(not 0 < slot < worker.kv_cache_config.num_blocks for slot in slots):
                raise ValueError("OneLA requires a live, non-null GDN slot")
            if len(set(slots)) != batch:
                raise ValueError("OneLA requires distinct GDN slots for different prompts")
            rows.append(slots)
        async_tensor_h2d(rows, out=table)
    return groups, table


class OneLABatch:
    """A fixed batch's read-only prompt views and append-only Decode records."""

    def __init__(
        self, worker: Any, batch: int, width: int, max_tokens: int, requests: list[Any] | None
    ) -> None:
        self.mrope_num_dims = worker.model_config.mrope_num_dims
        self._worker = worker
        storage: OneLAWorkspace = worker._gr_onela_workspace
        self.written, self.paths, self._history = storage.view(batch, width, max_tokens)
        self._progress = storage.progress
        self._max_tokens = max_tokens
        self._groups, self._slots = _group_slots(worker, batch, requests)
        self.step = 0
        self._pending: torch.Tensor | None = None

    @cached_property
    def layers(self) -> dict[str, OneLALayer]:
        # Replay only needs the device tables. Build Python proxies for
        # eager execution and capture, never for a graph-only request.
        mapping = self._worker._gr_beam_kv_cache_mapping
        native = self._worker.compilation_config.static_forward_context
        slots = {group: self._slots[i] for i, group in enumerate(self._groups)}
        return {
            entry.layer_name: OneLALayer(
                native[entry.layer_name],
                slots[entry.kv_cache_group_id],
                self._history[entry.layer_idx],
                self._progress,
            )
            for entry in mapping.layers
            if entry.kv_cache_group_id != mapping.full_attention_group_id
        }

    @classmethod
    def for_capture(cls, worker: Any, active: torch.Tensor) -> OneLABatch:
        batch, width = active.shape
        storage: OneLAWorkspace = worker._gr_onela_workspace
        if not 1 <= width <= storage.width:
            raise ValueError("Invalid OneLA capture width")
        session = cls(worker, batch, storage.width, storage.max_tokens, None)
        session._progress.zero_()
        session._pending = active
        return session

    def decode_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Text tokens share one position across the model's M-RoPE axes."""
        if not self.mrope_num_dims:
            return positions
        return positions.expand(self.mrope_num_dims, -1)

    @classmethod
    def from_prefill(cls, worker: Any, output: Any, stage: Any) -> OneLABatch:
        # Without chunked Prefill, the last Host block of each GDN group
        # identifies the same stable slots as prefill_state_indices on GPU.
        scheduled = output.scheduled_new_reqs
        by_id = {r.req_id: r for r in scheduled}
        if (
            len(scheduled) != len(by_id)
            or len(by_id) != len(stage.request_ids)
            or by_id.keys() != set(stage.request_ids)
        ):
            raise ValueError("OneLA requires one complete native Prefill per batch member")
        # Native rows may have been reordered. Decode uses the same logical
        # request order as the restored Prefill logits and full-attention KV.
        requests = [by_id[req_id] for req_id in stage.request_ids]
        cached = stage.user_kv_cached_tokens or stage.prefix_cached_tokens
        for request in requests:
            if (
                request.num_computed_tokens != cached
                or output.num_scheduled_tokens.get(request.req_id) != request.prompt_len - cached
                or len(request.block_ids) != len(worker._gr_beam_kv_cache_mapping.groups)
            ):
                raise ValueError("OneLA requires a complete prompt and all native cache groups")
        params = stage.beam_params
        return cls(worker, len(requests), params.beam_width, params.max_tokens, requests)

    def prepare(self, state: Any, active: torch.Tensor, step: int | None) -> None:
        if step is None or step != self.step or self._pending is not None:
            raise RuntimeError("OneLA requires consecutive Decode steps")
        batch = self.paths.size(0)
        if state.history_parent_ids.size(1) != self._max_tokens:
            raise ValueError("OneLA parent history must match the request budget")
        resolve_onela_parents(
            state.history_parent_ids[:batch],
            active,
            self.written,
            self.paths,
            state.error_code[:batch],
            step,
            ERROR_DISPATCH_STATE,
            progress=self._progress,
        )
        self._pending = active

    def bind_layers(self) -> dict[str, OneLALayer]:
        # Warmup and capture run the same step several times. Only Python
        # forwards consume layer.pending; graph replay bypasses this hook.
        if self._pending is None:
            raise RuntimeError("OneLA Decode requires prepared inputs")
        # Layer rows follow the compact mask, with a capacity stride between prompts.
        pending = (self._pending, self.paths[:, : self._pending.size(1)])
        for layer in self.layers.values():
            layer.pending = pending
        return self.layers

    def check_forward(self) -> None:
        if any(layer.pending is not None for layer in self.layers.values()):
            raise RuntimeError("OneLA Decode skipped a GDN layer")

    def finish(self) -> None:
        self._pending = None
        self.step += 1
