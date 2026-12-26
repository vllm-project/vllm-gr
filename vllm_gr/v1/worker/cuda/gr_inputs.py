# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Asynchronous scheduling CPU preparation and ordered device binding, independent of output consumption."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm_gr.ops.cuda.gr_stage_ops import bind_device_inputs_cuda
from vllm_gr.v1.attention.backends.beam_attn_metadata_layout import (
    build_async_batch_layout,
)
from vllm_gr.v1.beam.dispatch import GRStageMetadata
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView

ERROR_DISPATCH_STATE = 6


@dataclass(frozen=True)
class PreparedGRInputs:
    metadata: GRStageMetadata
    binding: Any
    staging_slot: int
    layout: dict[str, list[int]]
    batch_view: BeamBatchExecutionView | None = None

    @property
    def identity(self) -> tuple[str, int, int]:
        m = self.metadata
        return m.session_id, m.owner_generation, m.dispatch_id


class GRInputBuffers:
    """Two pinned upload slots, async H2D staging, and one fixed-address compute view.

    A slot belongs to a physical dispatch until its output is consumed. Writing
    a pinned slot immediately enqueues an asynchronous H2D DMA transfer onto a
    dedicated copy stream into a double-buffered device staging slot so PCIe
    transfers overlap with active GPU compute. ``upload()`` then waits on the
    slot's H2D event and performs a fast device-to-device copy into the
    fixed-address compute view captured by Decode CUDA Graphs.
    """

    def __init__(
        self,
        width: int,
        max_model_len: int,
        block_size: int,
        device: torch.device | str,
        *,
        max_batch: int = 1,
    ) -> None:
        if type(max_batch) is not int or max_batch < 1:
            raise ValueError("max_batch must be a positive integer")
        self.width = width
        self.max_batch = max_batch
        self.max_model_len, self.block_size = max_model_len, block_size
        self.max_blocks = (max_model_len + block_size - 1) // block_size
        rows = max_batch * width
        sizes = {
            "positions": rows,
            "query": max_batch + 1,
            "sequence": max_batch,
            "prefix_lengths": max_batch,
            "blocks": max_batch * self.max_blocks,
            "logits": rows,
            "suffix_query": rows + 1,
            "suffix_lengths": rows,
            "suffix_offsets": rows + 1,
        }
        total = sum(sizes.values())
        self.host = torch.empty((2, total), dtype=torch.int32, pin_memory=True)
        self.device = torch.empty(total, dtype=torch.int32, device=device)
        self._device_obj = self.device.device
        self._use_async_h2d = self._device_obj.type == "cuda"
        self.h2d_stream = (
            torch.cuda.Stream(device=self._device_obj) if self._use_async_h2d else None
        )
        if self._use_async_h2d:
            assert self.h2d_stream is not None
            # Allocate staging storage on h2d_stream so its first DMA write is
            # ordered after any prior allocator block reuse on that stream.
            with torch.cuda.stream(self.h2d_stream):
                self.staging_device: torch.Tensor | None = torch.empty(
                    (2, total), dtype=torch.int32, device=self._device_obj
                )
        else:
            self.staging_device = None
        self._d2d_done = [torch.Event(), torch.Event()]
        self._d2d_pending = [False, False]
        self.slices: dict[str, slice] = {}
        offset = 0
        for name, size in sizes.items():
            self.slices[name] = slice(offset, offset + size)
            offset += size
        self.h2d_done = [torch.Event(), torch.Event()]
        self.uploaded = [False, False]
        self.identities: list[tuple[str, int, int] | None] = [None, None]

    def prepare_cpu(
        self, metadata: GRStageMetadata, binding: Any, *, block_ids: list[list[int]], slot: int
    ) -> PreparedGRInputs:
        return self.prepare_cpu_batch(
            metadata,
            (binding,),
            block_ids_by_request=(block_ids,),
            slot=slot,
        )

    def prepare_cpu_batch(
        self,
        metadata: GRStageMetadata,
        bindings: tuple[Any, ...],
        *,
        block_ids_by_request: tuple[list[list[int]], ...],
        slot: int,
    ) -> PreparedGRInputs:
        view = BeamBatchExecutionView.from_stage_metadata(metadata)
        if view.kind != "decode" or view.input_width != self.width:
            raise ValueError(
                "Asynchronous scheduling input preparation requires fixed-width Decode metadata"
            )
        if (
            view.batch_size > self.max_batch
            or len(bindings) != view.batch_size
            or len(block_ids_by_request) != view.batch_size
            or tuple(binding.native_request_id for binding in bindings) != view.request_ids
            or any(binding.session_id != view.session_id for binding in bindings)
            or slot not in (0, 1)
        ):
            raise ValueError("Asynchronous scheduling input binding or staging slot mismatch")
        step = view.decode_step
        if (
            type(step) is not int
            or step < 0
            or step >= metadata.beam_params.max_tokens - 1
            or any(
                prompt + step >= self.max_model_len for prompt in view.num_prompt_tokens_by_request
            )
        ):
            raise ValueError(
                "Asynchronous scheduling inputs require supported CPU geometry and Host block IDs"
            )
        prompt_blocks: list[list[int]] = []
        for prompt, block_ids in zip(view.num_prompt_tokens_by_request, block_ids_by_request):
            if (
                not isinstance(block_ids, (tuple, list))
                or len(block_ids) != 1
                or not isinstance(block_ids[0], (tuple, list))
                or any(type(block) is not int or block < 0 for block in block_ids[0])
            ):
                raise ValueError("Asynchronous scheduling inputs require Host block IDs")
            required = (prompt + self.block_size - 1) // self.block_size
            if len(block_ids[0]) < required:
                raise ValueError("Asynchronous scheduling request is missing prompt KV block IDs")
            prompt_blocks.append(list(block_ids[0][:required]))
        layout = build_async_batch_layout(
            width=self.width,
            prompt_lengths=list(view.num_prompt_tokens_by_request),
            decode_step=step,
            block_ids_by_request=prompt_blocks,
            max_blocks=self.max_blocks,
        )
        # Only the selected slot's previous H2D can block this CPU write.
        if self.uploaded[slot] and not self.h2d_done[slot].query():
            self.h2d_done[slot].synchronize()
        host = self.host[slot].numpy()
        for name, values in layout.items():
            span = self.slices[name]
            host[span.start : span.start + len(values)] = values
        prepared = PreparedGRInputs(metadata, bindings, slot, layout, view)
        self.identities[slot] = prepared.identity
        if self._use_async_h2d:
            assert self.h2d_stream is not None and self.staging_device is not None
            if not hasattr(self.h2d_done[slot], "record"):
                self.h2d_done[slot] = torch.Event()
            with torch.cuda.stream(self.h2d_stream):
                if self._d2d_pending[slot]:
                    if not self._d2d_done[slot].query():
                        self.h2d_stream.wait_event(self._d2d_done[slot])
                    self._d2d_pending[slot] = False
                self.staging_device[slot].copy_(self.host[slot], non_blocking=True)
                self.h2d_done[slot].record(self.h2d_stream)
            self.uploaded[slot] = True
        return prepared

    def upload(self, prepared: PreparedGRInputs) -> dict[str, torch.Tensor]:
        slot = prepared.staging_slot
        if self.identities[slot] != prepared.identity:
            raise RuntimeError("Asynchronous scheduling staging identity changed before upload")
        stream = torch.cuda.current_stream(self._device_obj)
        if self._use_async_h2d:
            assert self.staging_device is not None
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing or not self.h2d_done[slot].query():
                stream.wait_event(self.h2d_done[slot])
            # Inform the caching allocator that the compute stream reads this
            # h2d_stream-allocated buffer so it stays live through the D2D copy.
            self.staging_device.record_stream(stream)
            self.device.copy_(self.staging_device[slot])
            self._d2d_done[slot].record(stream)
            self._d2d_pending[slot] = True
        else:
            self.device.copy_(self.host[slot], non_blocking=True)
            self.h2d_done[slot].record(stream)
            self.uploaded[slot] = True
        # Fresh views are intentional: no layout/view cache participates.
        return {
            name: self.device[span.start : span.start + len(prepared.layout[name])]
            for name, span in self.slices.items()
        }


class GRPrefillInputBuffers:
    """Double-buffered pinned H2D staging and constant views for GR Prefill inputs.

    Packs ``idx_mapping`` (int64) and ``query_start_loc`` (int32) into one
    pre-allocated pinned ring buffer so GR Prefill avoids per-step pinned
    allocations, two separate H2D transfers, and constant-buffer kernel launches.
    """

    def __init__(self, max_num_reqs: int, device: torch.device | str) -> None:
        if type(max_num_reqs) is not int or max_num_reqs < 1:
            raise ValueError("max_num_reqs must be a positive integer")
        self.max_num_reqs = max_num_reqs
        self.device = torch.device(device)
        idx_words = 2 * max_num_reqs
        qsl_words = max_num_reqs + 1
        # Keep each slot 8-byte aligned so slot 1 can view its prefix as int64.
        total_words = (idx_words + qsl_words + 1) & ~1
        self.host = torch.empty((2, total_words), dtype=torch.int32, pin_memory=True)
        self.device_staging = torch.empty((2, total_words), dtype=torch.int32, device=self.device)
        self._host_idx_np = [self.host[s, :idx_words].view(torch.int64).numpy() for s in (0, 1)]
        self._host_qsl_np = [
            self.host[s, idx_words : idx_words + qsl_words].numpy() for s in (0, 1)
        ]
        self._dev_idx = [self.device_staging[s, :idx_words].view(torch.int64) for s in (0, 1)]
        self._dev_qsl = [self.device_staging[s, idx_words : idx_words + qsl_words] for s in (0, 1)]
        self.cu_num_logits = torch.arange(max_num_reqs + 1, device=self.device, dtype=torch.int32)
        self.expanded_local_pos = torch.zeros(max_num_reqs, device=self.device, dtype=torch.int32)
        self.h2d_done = [torch.Event(), torch.Event()]
        self.uploaded = [False, False]
        self._next_slot = 0

    def stage_and_upload(
        self,
        idx_mapping_np: np.ndarray[Any, Any],
        num_scheduled_tokens_np: np.ndarray[Any, Any],
        num_tokens: int,
        num_reqs_padded: int,
    ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray[Any, Any], torch.Tensor, torch.Tensor]:
        """Stage and enqueue one packed H2D copy for GR Prefill metadata."""
        num_reqs = len(idx_mapping_np)
        if (
            not 1 <= num_reqs <= self.max_num_reqs
            or not num_reqs <= num_reqs_padded <= self.max_num_reqs
        ):
            raise ValueError("GR Prefill request count exceeds staging capacity")
        slot = self._next_slot
        self._next_slot ^= 1
        capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if self.uploaded[slot] and not capturing and not self.h2d_done[slot].query():
            self.h2d_done[slot].synchronize()
        self._host_idx_np[slot][:num_reqs] = idx_mapping_np
        qsl_host = self._host_qsl_np[slot]
        qsl_host[0] = 0
        np.cumsum(num_scheduled_tokens_np, out=qsl_host[1 : num_reqs + 1])
        qsl_host[num_reqs + 1 :] = num_tokens
        query_start_loc_np = qsl_host[: num_reqs_padded + 1].copy()
        stream = torch.cuda.current_stream(self.device)
        self.device_staging[slot].copy_(self.host[slot], non_blocking=True)
        if not capturing:
            self.h2d_done[slot].record(stream)
            self.uploaded[slot] = True
        return (
            self._dev_idx[slot][:num_reqs],
            self._dev_qsl[slot],
            query_start_loc_np,
            self.cu_num_logits[: num_reqs + 1],
            self.expanded_local_pos[:num_reqs],
        )


def bind_device_inputs(prepared: PreparedGRInputs, owner: Any) -> None:
    """Read the predecessor's device state on the compute stream, without D2H."""
    m = prepared.metadata
    bindings = prepared.binding if isinstance(prepared.binding, tuple) else (prepared.binding,)
    owner_bindings = getattr(owner, "bindings", (getattr(owner, "binding", None),))
    if bindings != owner_bindings or any(b.session_id != m.session_id for b in bindings):
        raise ValueError(
            "Asynchronous scheduling prepared inputs belong to a different execution owner"
        )
    state = owner.beam.state
    rows = owner.state_rows
    step = m.decode_step
    if step is None:
        raise ValueError("Asynchronous scheduling device binding requires Decode metadata")
    width = BeamBatchExecutionView.from_stage_metadata(m).input_width
    columns = min(step + 1, owner.prefixes.shape[1], state.sequence.shape[2])
    decode_step_buf = owner.beam.session.context.decode_step_buf
    suffix_lens = owner.metadata.suffix_seqlens_kv_device
    suffix_cu = owner.metadata.suffix_cu_seqlens_k_device
    contiguous_rows: slice | None = None
    if isinstance(rows, slice):
        contiguous_rows = rows
    elif owner_bindings and all(
        getattr(binding, "state_row", None) == idx for idx, binding in enumerate(owner_bindings)
    ):
        contiguous_rows = slice(0, len(owner_bindings))
    if contiguous_rows is not None and bind_device_inputs_cuda(
        initialized=state.is_initialized[contiguous_rows],
        finished=state.is_finished[contiguous_rows],
        error=state.error_code[contiguous_rows],
        count=state.num_generated_tokens[contiguous_rows],
        actual_step=state.num_decode_steps[contiguous_rows],
        active_view=state.active_mask[contiguous_rows, :width],
        in_ids_view=state.input_ids[contiguous_rows, :width],
        seq_view=state.sequence[contiguous_rows, :width, :],
        device_positions=owner.device_positions,
        execution_mask=owner.execution_mask,
        input_ids=owner.input_ids,
        positions=owner.positions,
        decode_step_buf=decode_step_buf,
        prefixes=owner.prefixes,
        suffix_lens=suffix_lens,
        suffix_cu=suffix_cu,
        step=step,
        columns=columns,
        error_code=ERROR_DISPATCH_STATE,
    ):
        return
    initialized, finished = state.is_initialized[rows], state.is_finished[rows]
    error = state.error_code[rows]
    count, actual_step = state.num_generated_tokens[rows], state.num_decode_steps[rows]
    mismatch = (
        ~finished & (error == 0) & (~initialized | (actual_step != step) | (count != step + 1))
    )
    dispatch_error = torch.where(mismatch, ERROR_DISPATCH_STATE, error)
    state.error_code[rows] = dispatch_error
    running = initialized & ~finished & (dispatch_error == 0)
    mask = running[:, None] & state.active_mask[rows, :width]
    flat_mask = mask.reshape(-1)
    owner.execution_mask.copy_(flat_mask)
    owner.input_ids.copy_(torch.where(flat_mask, state.input_ids[rows, :width].reshape(-1), 0))
    owner.positions.copy_(torch.where(flat_mask, owner.device_positions, 0))
    decode_step_buf.copy_(torch.where(running.all(), step, -1).reshape(1))
    owner.prefixes.fill_(-1)
    owner.prefixes[:, :columns].copy_(
        torch.where(
            mask.reshape(-1, 1),
            state.sequence[rows, :width, :columns].reshape(-1, columns),
            -1,
        )
    )
    lengths = torch.where(running, step + 1, 1).repeat_interleave(width)
    suffix_lens.copy_(lengths)
    suffix_cu[0].zero_()
    torch.cumsum(
        lengths,
        dim=0,
        out=suffix_cu[1:],
    )
