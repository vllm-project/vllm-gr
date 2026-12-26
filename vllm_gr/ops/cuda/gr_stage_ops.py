# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Fused CUDA/Triton stage-boundary helpers for persistent Beam Prefill and Decode."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Triton JIT functions intentionally use its untyped DSL values.
# mypy: disable-error-code="misc,no-untyped-def"

# Single-CTA fused stage helpers cover all supported beam batch sizes (1..8)
# with headroom while avoiding single-block serialization on large batches.
MAX_FUSED_STAGE_BATCH_SIZE = 16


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
        (~fin_all) & (err_all == 0) & ((~init_all) | (act_all != step) | (cnt_all != step + 1))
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
    for b in range(batch_size):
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


@triton.jit
def _write_stage_control_kernel(
    num_generated_ptr,
    is_finished_ptr,
    error_code_ptr,
    control_ptr,
    batch_size,
    BATCH_BLOCK: tl.constexpr,
):
    """Fuse the three per-stage control snapshot scalars into one launch."""
    offs = tl.arange(0, BATCH_BLOCK)
    valid = offs < batch_size
    gen = tl.load(num_generated_ptr + offs, mask=valid, other=-2147483648)
    fin = tl.load(is_finished_ptr + offs, mask=valid, other=1) != 0
    err = tl.load(error_code_ptr + offs, mask=valid, other=-2147483648)
    max_gen = tl.max(gen, axis=0)
    prev_gen = tl.load(control_ptr)
    all_fin = tl.sum((valid & fin).to(tl.int32), axis=0) == batch_size
    any_err = tl.sum((valid & (err != 0)).to(tl.int32), axis=0) > 0
    max_err = tl.max(err, axis=0)
    tl.store(control_ptr, max_gen - prev_gen)
    tl.store(control_ptr + 1, (all_fin | any_err).to(tl.int32))
    tl.store(control_ptr + 2, max_err)


@triton.jit
def _snapshot_admit_control_kernel(
    num_generated_ptr,
    control_ptr,
    batch_size,
    BATCH_BLOCK: tl.constexpr,
):
    """Snapshot max(num_generated[:batch_size]) directly into control[0]."""
    offs = tl.arange(0, BATCH_BLOCK)
    valid = offs < batch_size
    gen = tl.load(num_generated_ptr + offs, mask=valid, other=-2147483648)
    tl.store(control_ptr, tl.max(gen, axis=0))


@triton.jit
def _prepare_prefill_stage_kernel(
    num_generated_ptr,
    control_ptr,
    temperatures_ptr,
    prefixes_ptr,
    batch_size,
    temp_numel,
    prefix_numel,
    temp_blocks,
    temperature,
    BATCH_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fuse Prefill admit control snapshot, temperature fill, and prefix fill."""
    pid = tl.program_id(0)
    if pid == 0:
        b_offs = tl.arange(0, BATCH_BLOCK)
        b_valid = b_offs < batch_size
        gen = tl.load(num_generated_ptr + b_offs, mask=b_valid, other=-2147483648)
        tl.store(control_ptr, tl.max(gen, axis=0))
    if pid < temp_blocks:
        t_offs = pid * BLOCK + tl.arange(0, BLOCK)
        t_val = tl.full((BLOCK,), temperature, dtype=temperatures_ptr.dtype.element_ty)
        tl.store(temperatures_ptr + t_offs, t_val, mask=t_offs < temp_numel)
    else:
        p_pid = pid - temp_blocks
        p_offs = p_pid * BLOCK + tl.arange(0, BLOCK)
        p_val = tl.full((BLOCK,), -1, dtype=prefixes_ptr.dtype.element_ty)
        tl.store(prefixes_ptr + p_offs, p_val, mask=p_offs < prefix_numel)


@triton.jit
def _prepare_gr_prefill_inputs_kernel(
    input_ids_ptr,
    positions_ptr,
    seq_lens_ptr,
    query_start_loc_out_ptr,
    logits_indices_ptr,
    is_padding_ptr,
    next_prefill_tokens_ptr,
    next_prefill_tokens_stride,
    num_lookahead,
    idx_mapping_ptr,
    staging_qsl_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prefill_lens_ptr,
    num_computed_tokens_ptr,
    last_sampled_tokens_ptr,
    max_num_reqs,
    num_tokens,
    num_tokens_after_padding,
    FILL_IS_PADDING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    LOOKAHEAD_BLOCK: tl.constexpr,
):
    """Fuse GR Prefill input_ids, positions, seq_lens, query_start_loc, is_padding, and logits."""
    batch_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if batch_idx == num_reqs:
        for i in tl.range(0, max_num_reqs + 1, BLOCK_SIZE):
            offs = i + tl.arange(0, BLOCK_SIZE)
            mask = offs <= max_num_reqs
            val = tl.load(staging_qsl_ptr + offs, mask=mask, other=0)
            tl.store(query_start_loc_out_ptr + offs, val, mask=mask)
        for i in tl.range(num_reqs, max_num_reqs, BLOCK_SIZE):
            offs = i + tl.arange(0, BLOCK_SIZE)
            mask = offs < max_num_reqs
            tl.store(seq_lens_ptr + offs, 0, mask=mask)
        if FILL_IS_PADDING:
            for i in tl.range(num_tokens, num_tokens_after_padding, BLOCK_SIZE):
                offs = i + tl.arange(0, BLOCK_SIZE)
                mask = offs < num_tokens_after_padding
                tl.store(
                    is_padding_ptr + offs,
                    tl.full((BLOCK_SIZE,), True, dtype=tl.int1),
                    mask=mask,
                )
        return

    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)
    prefill_len = tl.load(prefill_lens_ptr + req_state_idx)
    num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)

    query_start = tl.load(staging_qsl_ptr + batch_idx)
    query_end = tl.load(staging_qsl_ptr + batch_idx + 1)
    query_len = query_end - query_start

    seq_len = num_computed + query_len
    tl.store(seq_lens_ptr + batch_idx, seq_len)
    tl.store(logits_indices_ptr + batch_idx, (query_end - 1).to(tl.int64))

    is_prefill = num_computed < prefill_len
    request_ptr = all_token_ids_ptr + req_state_idx * all_token_ids_stride
    for i in tl.range(0, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        pos = num_computed + block
        tl.store(
            positions_ptr + query_start + block,
            pos.to(positions_ptr.dtype.element_ty),
            mask=mask,
        )
        if FILL_IS_PADDING:
            tl.store(
                is_padding_ptr + query_start + block,
                tl.full((BLOCK_SIZE,), False, dtype=tl.int1),
                mask=mask,
            )
        if is_prefill:
            tokens = tl.load(request_ptr + pos, mask=mask, other=0)
            tl.store(input_ids_ptr + query_start + block, tokens, mask=mask)

    if is_prefill and num_lookahead > 0:
        lookahead = tl.arange(0, LOOKAHEAD_BLOCK)
        la_pos = seq_len + lookahead
        in_lookahead = lookahead < num_lookahead
        la_tokens = tl.load(
            request_ptr + la_pos,
            mask=in_lookahead & (la_pos < prefill_len),
            other=0,
        )
        tl.store(
            next_prefill_tokens_ptr + lookahead * next_prefill_tokens_stride + req_state_idx,
            la_tokens,
            mask=in_lookahead,
        )

    # Match native _combine_sampled_and_draft_tokens_kernel when num_draft_tokens == 0
    # and num_new_sampled_tokens == 1.
    if seq_len > prefill_len:
        last_token_id = tl.load(last_sampled_tokens_ptr + req_state_idx)
        tl.store(input_ids_ptr + query_end - 1, last_token_id)


def bind_device_inputs_cuda(
    *,
    initialized: torch.Tensor,
    finished: torch.Tensor,
    error: torch.Tensor,
    count: torch.Tensor,
    actual_step: torch.Tensor,
    active_view: torch.Tensor,
    in_ids_view: torch.Tensor,
    seq_view: torch.Tensor,
    device_positions: torch.Tensor,
    execution_mask: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    decode_step_buf: torch.Tensor,
    prefixes: torch.Tensor,
    suffix_lens: torch.Tensor,
    suffix_cu: torch.Tensor,
    step: int,
    columns: int,
    error_code: int,
) -> bool:
    """Launch fused Decode device-input binding if geometry is supported; else False."""
    batch_size = int(initialized.shape[0])
    width = int(active_view.shape[1])
    prefix_cols = int(prefixes.shape[1])
    if not (
        initialized.is_cuda
        and 1 <= batch_size <= MAX_FUSED_STAGE_BATCH_SIZE
        and width >= 1
        and initialized.is_contiguous()
        and finished.is_contiguous()
        and error.is_contiguous()
        and count.is_contiguous()
        and actual_step.is_contiguous()
        and active_view.stride(1) == 1
        and in_ids_view.stride(1) == 1
        and seq_view.stride(2) == 1
        and device_positions.is_contiguous()
        and execution_mask.is_contiguous()
        and input_ids.is_contiguous()
        and positions.is_contiguous()
        and prefixes.stride(1) == 1
        and suffix_lens.is_contiguous()
        and suffix_cu.is_contiguous()
    ):
        return False
    _bind_device_inputs_kernel[(1,)](
        initialized,
        finished,
        error,
        count,
        actual_step,
        active_view,
        in_ids_view,
        seq_view,
        device_positions,
        execution_mask,
        input_ids,
        positions,
        decode_step_buf,
        prefixes,
        suffix_lens,
        suffix_cu,
        active_view.stride(0),
        in_ids_view.stride(0),
        seq_view.stride(0),
        seq_view.stride(1),
        prefixes.stride(0),
        batch_size,
        width,
        step,
        columns,
        prefix_cols,
        ERROR_CODE=error_code,
        BATCH_BLOCK=triton.next_power_of_2(batch_size),
        WIDTH_BLOCK=min(triton.next_power_of_2(width), 128),
        PREFIX_BLOCK=8,
        num_warps=4,
    )
    return True


def write_stage_control_cuda(
    num_generated: torch.Tensor,
    is_finished: torch.Tensor,
    error_code: torch.Tensor,
    control: torch.Tensor,
    batch_size: int,
) -> bool:
    """Launch fused stage-control snapshot write if geometry is supported; else False."""
    if not (
        num_generated.is_cuda
        and 1 <= batch_size <= MAX_FUSED_STAGE_BATCH_SIZE
        and num_generated.is_contiguous()
        and is_finished.is_contiguous()
        and error_code.is_contiguous()
        and control.is_contiguous()
    ):
        return False
    _write_stage_control_kernel[(1,)](
        num_generated,
        is_finished,
        error_code,
        control,
        batch_size,
        BATCH_BLOCK=triton.next_power_of_2(batch_size),
        num_warps=1,
    )
    return True


def snapshot_admit_control_cuda(
    num_generated: torch.Tensor,
    control: torch.Tensor,
    batch_size: int,
) -> bool:
    """Launch fused admit-control snapshot if geometry is supported; else False."""
    if not (
        num_generated.is_cuda
        and 1 <= batch_size <= MAX_FUSED_STAGE_BATCH_SIZE
        and num_generated.is_contiguous()
        and control.is_contiguous()
    ):
        return False
    _snapshot_admit_control_kernel[(1,)](
        num_generated,
        control,
        batch_size,
        BATCH_BLOCK=triton.next_power_of_2(batch_size),
        num_warps=1,
    )
    return True


def prepare_prefill_stage_cuda(
    *,
    num_generated: torch.Tensor,
    control: torch.Tensor,
    temperatures: torch.Tensor,
    prefixes: torch.Tensor,
    batch_size: int,
    temperature: float,
) -> bool:
    """Launch fused Prefill stage init (admit control + temperatures + prefixes)."""
    if not (
        num_generated.is_cuda
        and 1 <= batch_size <= MAX_FUSED_STAGE_BATCH_SIZE
        and num_generated.is_contiguous()
        and control.is_contiguous()
        and temperatures.is_cuda
        and temperatures.is_contiguous()
        and prefixes.is_cuda
        and prefixes.is_contiguous()
    ):
        return False
    block = 256
    temp_numel = temperatures.numel()
    prefix_numel = prefixes.numel()
    temp_blocks = triton.cdiv(temp_numel, block)
    prefix_blocks = triton.cdiv(prefix_numel, block)
    total_blocks = max(1, temp_blocks + prefix_blocks)
    _prepare_prefill_stage_kernel[(total_blocks,)](
        num_generated,
        control,
        temperatures,
        prefixes,
        batch_size,
        temp_numel,
        prefix_numel,
        temp_blocks,
        float(temperature),
        BATCH_BLOCK=triton.next_power_of_2(batch_size),
        BLOCK=block,
        num_warps=4,
    )
    return True


def prepare_gr_prefill_inputs_cuda(
    *,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc_out: torch.Tensor,
    logits_indices: torch.Tensor,
    is_padding: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
    staging_qsl: torch.Tensor,
    all_token_ids: torch.Tensor,
    prefill_len: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    max_num_reqs: int,
    num_tokens: int,
    num_tokens_after_padding: int,
    fill_is_padding: bool,
) -> bool:
    """Launch fused GR Prefill input preparation if geometry is supported; else False."""
    num_reqs = int(idx_mapping.shape[0])
    if not (
        input_ids.is_cuda
        and 1 <= num_reqs <= max_num_reqs
        and input_ids.is_contiguous()
        and positions.is_contiguous()
        and seq_lens.is_contiguous()
        and seq_lens.shape[0] >= max_num_reqs
        and query_start_loc_out.is_contiguous()
        and query_start_loc_out.shape[0] >= max_num_reqs + 1
        and logits_indices.is_contiguous()
        and logits_indices.shape[0] >= num_reqs
        and is_padding.is_contiguous()
        and is_padding.shape[0] >= num_tokens_after_padding
        and next_prefill_tokens.ndim == 2
        and next_prefill_tokens.stride(1) == 1
        and idx_mapping.is_contiguous()
        and staging_qsl.is_contiguous()
        and staging_qsl.shape[0] >= max_num_reqs + 1
        and all_token_ids.ndim == 2
        and all_token_ids.stride(1) == 1
        and prefill_len.is_contiguous()
        and num_computed_tokens.is_contiguous()
        and last_sampled_tokens.is_contiguous()
        and last_sampled_tokens.numel() == last_sampled_tokens.shape[0]
    ):
        return False
    num_lookahead = int(next_prefill_tokens.shape[0])
    _prepare_gr_prefill_inputs_kernel[(num_reqs + 1,)](
        input_ids,
        positions,
        seq_lens,
        query_start_loc_out,
        logits_indices,
        is_padding,
        next_prefill_tokens,
        next_prefill_tokens.stride(0),
        num_lookahead,
        idx_mapping,
        staging_qsl,
        all_token_ids,
        all_token_ids.stride(0),
        prefill_len,
        num_computed_tokens,
        last_sampled_tokens,
        max_num_reqs,
        num_tokens,
        num_tokens_after_padding,
        FILL_IS_PADDING=fill_is_padding,
        BLOCK_SIZE=1024,
        LOOKAHEAD_BLOCK=triton.next_power_of_2(max(1, num_lookahead)),
    )
    return True


__all__ = [
    "MAX_FUSED_STAGE_BATCH_SIZE",
    "bind_device_inputs_cuda",
    "prepare_gr_prefill_inputs_cuda",
    "prepare_prefill_stage_cuda",
    "snapshot_admit_control_cuda",
    "write_stage_control_cuda",
]
