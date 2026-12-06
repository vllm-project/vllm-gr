# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Asynchronous scheduling CPU preparation and ordered device binding, independent of output consumption."""

from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl

from vllm_gr.v1.attention.backends.beam_attn_metadata_layout import (
    build_async_batch_layout,
)
from vllm_gr.v1.beam.dispatch import GRStageMetadata
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView

# Triton JIT functions intentionally use its untyped DSL values.
# mypy: disable-error-code="misc,no-untyped-def"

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
        self.staging_device = (
            torch.empty((2, total), dtype=torch.int32, device=self._device_obj)
            if self._use_async_h2d
            else None
        )
        self.h2d_stream = (
            torch.cuda.Stream(device=self._device_obj) if self._use_async_h2d else None
        )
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
                if self._d2d_pending[slot] and not self._d2d_done[slot].query():
                    self.h2d_stream.wait_event(self._d2d_done[slot])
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
            if not self.h2d_done[slot].query():
                stream.wait_event(self.h2d_done[slot])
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


@triton.jit
def _bind_device_inputs_kernel(
    initialized_ptr,
    finished_ptr,
    error_ptr,
    count_ptr,
    actual_step_ptr,
    active_mask_ptr,
    state_input_ids_ptr,
    state_seq_ptr,
    device_positions_ptr,
    out_exec_mask_ptr,
    out_input_ids_ptr,
    out_positions_ptr,
    out_decode_step_ptr,
    out_prefixes_ptr,
    out_suffix_lens_ptr,
    out_suffix_cu_ptr,
    stride_am_b,
    stride_id_b,
    stride_sq_b,
    stride_sq_w,
    stride_px_r,
    batch_size,
    width,
    step,
    columns,
    prefix_cols,
    ERROR_CODE: tl.constexpr,
    BATCH_BLOCK: tl.constexpr,
    WIDTH_BLOCK: tl.constexpr,
    PREFIX_BLOCK: tl.constexpr,
):
    """Fuse Decode device-state validation, input binding, prefixes, and suffix cumsum."""
    b_offs = tl.arange(0, BATCH_BLOCK)
    b_valid = b_offs < batch_size
    init_all = tl.load(initialized_ptr + b_offs, mask=b_valid, other=0) != 0
    fin_all = tl.load(finished_ptr + b_offs, mask=b_valid, other=1) != 0
    err_all = tl.load(error_ptr + b_offs, mask=b_valid, other=0)
    cnt_all = tl.load(count_ptr + b_offs, mask=b_valid, other=0)
    act_all = tl.load(actual_step_ptr + b_offs, mask=b_valid, other=0)
    mismatch_all = (
        (~fin_all)
        & (err_all == 0)
        & ((~init_all) | (act_all != step) | (cnt_all != step + 1))
    )
    disp_err_all = tl.where(mismatch_all, ERROR_CODE, err_all)
    tl.store(error_ptr + b_offs, disp_err_all, mask=b_valid)

    running_all = b_valid & init_all & (~fin_all) & (disp_err_all == 0)
    running_i32 = running_all.to(tl.int32)
    all_running = tl.sum(running_i32, axis=0) == batch_size
    step_val = tl.where(all_running, step, -1)
    tl.store(out_decode_step_ptr, step_val.to(out_decode_step_ptr.dtype.element_ty))
    tl.store(out_suffix_cu_ptr, tl.zeros((), dtype=out_suffix_cu_ptr.dtype.element_ty))

    cum_offset = 0
    c_offs_base = tl.arange(0, PREFIX_BLOCK)
    for b in range(0, batch_size):
        running_b = tl.sum(tl.where(b_offs == b, running_i32, 0), axis=0) != 0
        len_b = tl.where(running_b, step + 1, 1)
        for w0 in range(0, width, WIDTH_BLOCK):
            w_offs = w0 + tl.arange(0, WIDTH_BLOCK)
            w_valid = w_offs < width
            flat_r = b * width + w_offs
            active_w = (
                tl.load(active_mask_ptr + b * stride_am_b + w_offs, mask=w_valid, other=0) != 0
            )
            mask_w = running_b & active_w
            in_ids_w = tl.load(
                state_input_ids_ptr + b * stride_id_b + w_offs, mask=w_valid, other=0
            )
            dev_pos_w = tl.load(device_positions_ptr + flat_r, mask=w_valid, other=0)
            tl.store(
                out_exec_mask_ptr + flat_r,
                mask_w.to(out_exec_mask_ptr.dtype.element_ty),
                mask=w_valid,
            )
            tl.store(
                out_input_ids_ptr + flat_r,
                tl.where(mask_w, in_ids_w, 0).to(out_input_ids_ptr.dtype.element_ty),
                mask=w_valid,
            )
            tl.store(
                out_positions_ptr + flat_r,
                tl.where(mask_w, dev_pos_w, 0).to(out_positions_ptr.dtype.element_ty),
                mask=w_valid,
            )
            tl.store(
                out_suffix_lens_ptr + flat_r,
                tl.where(w_valid, len_b, 0).to(out_suffix_lens_ptr.dtype.element_ty),
                mask=w_valid,
            )
            tl.store(
                out_suffix_cu_ptr + flat_r + 1,
                (cum_offset + (w_offs + 1) * len_b).to(out_suffix_cu_ptr.dtype.element_ty),
                mask=w_valid,
            )
            for c0 in range(0, prefix_cols, PREFIX_BLOCK):
                c_offs = c0 + c_offs_base
                c_valid = c_offs < prefix_cols
                c_copy = c_offs < columns
                mask_2d = w_valid[:, None] & c_valid[None, :]
                seq_2d = tl.load(
                    state_seq_ptr
                    + b * stride_sq_b
                    + w_offs[:, None] * stride_sq_w
                    + c_offs[None, :],
                    mask=w_valid[:, None] & c_copy[None, :],
                    other=-1,
                )
                val_2d = tl.where(mask_w[:, None] & c_copy[None, :], seq_2d, -1)
                tl.store(
                    out_prefixes_ptr + flat_r[:, None] * stride_px_r + c_offs[None, :],
                    val_2d.to(out_prefixes_ptr.dtype.element_ty),
                    mask=mask_2d,
                )
        cum_offset += width * len_b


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
    contiguous_rows: slice | None = None
    if isinstance(rows, slice):
        contiguous_rows = rows
    elif owner_bindings and all(
        getattr(binding, "state_row", None) == idx for idx, binding in enumerate(owner_bindings)
    ):
        contiguous_rows = slice(0, len(owner_bindings))
    if contiguous_rows is not None:
        initialized = state.is_initialized[contiguous_rows]
        finished = state.is_finished[contiguous_rows]
        error = state.error_code[contiguous_rows]
        count = state.num_generated_tokens[contiguous_rows]
        actual_step = state.num_decode_steps[contiguous_rows]
        batch_size = int(initialized.shape[0])
        active_view = state.active_mask[contiguous_rows, :width]
        in_ids_view = state.input_ids[contiguous_rows, :width]
        columns = min(step + 1, owner.prefixes.shape[1], state.sequence.shape[2])
        seq_view = state.sequence[contiguous_rows, :width, :]
        prefix_cols = int(owner.prefixes.shape[1])
        decode_step_buf = owner.beam.session.context.decode_step_buf
        suffix_lens = owner.metadata.suffix_seqlens_kv_device
        suffix_cu = owner.metadata.suffix_cu_seqlens_k_device
        if (
            initialized.is_cuda
            and 1 <= batch_size <= 64
            and width >= 1
            and initialized.is_contiguous()
            and finished.is_contiguous()
            and error.is_contiguous()
            and count.is_contiguous()
            and actual_step.is_contiguous()
            and active_view.stride(1) == 1
            and in_ids_view.stride(1) == 1
            and seq_view.stride(2) == 1
            and owner.device_positions.is_contiguous()
            and owner.execution_mask.is_contiguous()
            and owner.input_ids.is_contiguous()
            and owner.positions.is_contiguous()
            and owner.prefixes.stride(1) == 1
            and suffix_lens.is_contiguous()
            and suffix_cu.is_contiguous()
        ):
            _bind_device_inputs_kernel[(1,)](
                initialized,
                finished,
                error,
                count,
                actual_step,
                active_view,
                in_ids_view,
                seq_view,
                owner.device_positions,
                owner.execution_mask,
                owner.input_ids,
                owner.positions,
                decode_step_buf,
                owner.prefixes,
                suffix_lens,
                suffix_cu,
                active_view.stride(0),
                in_ids_view.stride(0),
                seq_view.stride(0),
                seq_view.stride(1),
                owner.prefixes.stride(0),
                batch_size,
                width,
                step,
                columns,
                prefix_cols,
                ERROR_CODE=ERROR_DISPATCH_STATE,
                BATCH_BLOCK=triton.next_power_of_2(batch_size),
                WIDTH_BLOCK=min(triton.next_power_of_2(width), 128),
                PREFIX_BLOCK=8,
                num_warps=4,
            )
            return
    initialized, finished = state.is_initialized[rows], state.is_finished[rows]
    error = state.error_code[rows]
    count, actual_step = state.num_generated_tokens[rows], state.num_decode_steps[rows]
    active_view = state.active_mask[rows, :width]
    in_ids_view = state.input_ids[rows, :width]
    columns = min(step + 1, owner.prefixes.shape[1], state.sequence.shape[2])
    decode_step_buf = owner.beam.session.context.decode_step_buf
    suffix_lens = owner.metadata.suffix_seqlens_kv_device
    suffix_cu = owner.metadata.suffix_cu_seqlens_k_device
    mismatch = (
        ~finished & (error == 0) & (~initialized | (actual_step != step) | (count != step + 1))
    )
    dispatch_error = torch.where(mismatch, ERROR_DISPATCH_STATE, error)
    state.error_code[rows] = dispatch_error
    running = initialized & ~finished & (dispatch_error == 0)
    mask = running[:, None] & active_view
    flat_mask = mask.reshape(-1)
    owner.execution_mask.copy_(flat_mask)
    owner.input_ids.copy_(torch.where(flat_mask, in_ids_view.reshape(-1), 0))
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
