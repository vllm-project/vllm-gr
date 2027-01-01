# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Asynchronous scheduling CPU preparation and ordered device binding, independent of output consumption."""

from dataclasses import dataclass
from typing import Any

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


class PinnedHostSlotBuffers:
    """Two pinned int32 host staging slots with per-slot H2D completion fencing.

    Callers wait on the selected slot's previous H2D event before overwriting
    pinned host memory, then enqueue a non-blocking copy into the target device
    buffer and record its completion event on the copy stream.
    """

    def __init__(self, slot_words: int) -> None:
        self.host = torch.empty((2, slot_words), dtype=torch.int32, pin_memory=True)
        self.h2d_done = [torch.Event(), torch.Event()]
        self.uploaded = [False, False]

    def _wait_host_slot(self, slot: int) -> None:
        """Wait for any pending H2D copy from ``self.host[slot]`` before overwriting it."""
        if self.uploaded[slot] and not self.h2d_done[slot].query():
            self.h2d_done[slot].synchronize()

    def _copy_host_slot(self, slot: int, dst: torch.Tensor, stream: Any) -> None:
        """Copy ``self.host[slot]`` into ``dst`` asynchronously and fence ``slot``."""
        if not hasattr(self.h2d_done[slot], "record"):
            self.h2d_done[slot] = torch.Event()
        dst.copy_(self.host[slot], non_blocking=True)
        self.h2d_done[slot].record(stream)
        self.uploaded[slot] = True


class GRInputBuffers(PinnedHostSlotBuffers):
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
        super().__init__(total)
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
        if view.kind != "decode" or not 1 <= view.input_width <= self.width:
            raise ValueError(
                "Asynchronous scheduling input preparation requires Decode metadata "
                "within input buffer width"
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
            width=view.input_width,
            prompt_lengths=list(view.num_prompt_tokens_by_request),
            decode_step=step,
            block_ids_by_request=prompt_blocks,
            max_blocks=self.max_blocks,
        )
        # Only the selected slot's previous H2D can block this CPU write.
        self._wait_host_slot(slot)
        host = self.host[slot].numpy()
        for name, values in layout.items():
            span = self.slices[name]
            host[span.start : span.start + len(values)] = values
        prepared = PreparedGRInputs(metadata, bindings, slot, layout, view)
        self.identities[slot] = prepared.identity
        if self._use_async_h2d:
            assert self.h2d_stream is not None and self.staging_device is not None
            with torch.cuda.stream(self.h2d_stream):
                if self._d2d_pending[slot]:
                    if not self._d2d_done[slot].query():
                        self.h2d_stream.wait_event(self._d2d_done[slot])
                    self._d2d_pending[slot] = False
                self._copy_host_slot(slot, self.staging_device[slot], self.h2d_stream)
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
            self._copy_host_slot(slot, self.device, stream)
        # Fresh views are intentional: no layout/view cache participates.
        return {
            name: self.device[span.start : span.start + len(prepared.layout[name])]
            for name, span in self.slices.items()
        }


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
