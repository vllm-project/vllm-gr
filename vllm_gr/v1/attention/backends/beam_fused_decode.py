# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Launch the SM80 or SM90 fused Beam decode kernel."""

from functools import lru_cache

import torch
import triton

from vllm_gr.v1.attention.backends.cuda.beam_decode_dispatch import BeamDecodeConfig


@lru_cache(maxsize=128)
def _fa3_prefix_schedule(
    batch: int, width: int, group: int, kv_heads: int, capacity: int, sm_count: int
) -> tuple[int, int, int, int]:
    """Static bounds only. Real lengths are read on every device replay.

    Use the paged FA3 packed-query geometry to bound the number of independent
    softmax maxima. The fused CTA processes those regions itself. It never
    launches split-KV work or materializes a global partial-output tensor.
    """
    # FA3 uses 128-query tiles (one 64-query tile for a small packed group).
    blocks = kv_heads * triton.cdiv(width * group, 128)
    tiles = triton.cdiv(capacity, 128)
    # Limit the extra cross-request length reads to small grids. Large grids
    # and small tables retain the ordinary one-pass online softmax.
    if tiles <= 4 or blocks * 5 >= sm_count * 4 or batch > 8:
        return batch, blocks, sm_count, 1

    # Match the FA3 wave-efficiency criterion for the variable-length upper
    # bound. A single long request can dominate all of the others.
    waves = [
        blocks * n / triton.cdiv(blocks * n, sm_count)
        for n in range(1, min(tiles, sm_count, 128) + 1)
    ]
    cutoff = max(waves) * 0.85
    limit = next(i for i, score in enumerate(waves, 1) if score >= cutoff)
    return batch, blocks, sm_count, limit


def fused_beam_decode_attention_(
    *,
    output: torch.Tensor,
    query: torch.Tensor,
    prefix_key: torch.Tensor,
    prefix_value: torch.Tensor,
    prefix_block_table: torch.Tensor,
    prefix_lengths: torch.Tensor,
    cu_query: torch.Tensor,
    suffix_key: torch.Tensor,
    suffix_value: torch.Tensor,
    slot: int,
    decode_step: torch.Tensor,
    active_mask: torch.Tensor | None,
    beam_width: int,
    scale: float,
    config: BeamDecodeConfig,
) -> None:
    """Write one decode query per beam using the validated CUDA dispatch layout.

    Q and output are [requests * beam_width, query_heads, dim]. The prefix
    tensors are logical [page, token, kv_head, dim] views; suffix tensors are
    [slot, beam row, kv_head, step, dim] views. Per-request lengths, page IDs,
    row starts, step and mask are read on device on every replay.
    """
    _, heads, dim = query.shape
    _, page_size, kv_heads, _ = prefix_key.shape
    group = heads // kv_heads
    batch = prefix_lengths.shape[0]
    grid = (config.query_tiles(beam_width, group), kv_heads, batch)
    extra = {}
    if config.fa_version == 3:
        from vllm_gr.v1.attention.backends.beam_fused_decode_sm90 import (
            _fused_beam_decode_sm90_kernel,
        )
        from vllm_gr.v1.attention.backends.beam_prefix_policy import multi_processor_count

        extra["SCHEDULE"] = _fa3_prefix_schedule(
            batch,
            beam_width,
            group,
            kv_heads,
            prefix_block_table.shape[1] * page_size,
            multi_processor_count(query.device.index),
        )
        kernel = _fused_beam_decode_sm90_kernel
    else:
        from vllm_gr.v1.attention.backends.beam_fused_decode_sm80 import (
            _fused_beam_decode_sm80_kernel,
        )

        kernel = _fused_beam_decode_sm80_kernel
    kernel[grid](
        query,
        prefix_key,
        prefix_value,
        prefix_block_table,
        prefix_lengths,
        cu_query,
        suffix_key,
        suffix_value,
        decode_step,
        active_mask,
        output,
        slot,
        query.stride(),
        prefix_key.stride(),
        prefix_value.stride(),
        prefix_block_table.stride(),
        prefix_lengths.stride(0),
        cu_query.stride(0),
        suffix_key.stride(),
        suffix_value.stride(),
        active_mask.stride(0) if active_mask is not None else 0,
        output.stride(),
        group,
        dim,
        page_size,
        suffix_key.shape[3],
        scale,
        active_mask is not None,
        config.block_m,
        config.block_n,
        max(16, triton.next_power_of_2(dim)),
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        **extra,
    )
