# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Fused CUDA/Triton input preparation kernel for V2 GR Prefill."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Triton JIT functions intentionally use its untyped DSL values.
# mypy: disable-error-code="misc,no-untyped-def"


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


__all__ = ["prepare_gr_prefill_inputs_cuda"]
