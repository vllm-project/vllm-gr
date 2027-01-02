# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Execute exact CUDA Top-K over compact vocabulary projections."""

import torch

from vllm_gr.ops.cuda.unconstrained_topk_mcap import (
    LOCAL_TILE_SIZE,
    MCarryTopKScratch,
    repair_emit,
    stream_slice,
    unconstrained_topk_mcap_out,
)
from vllm_gr.v1.worker.cuda.head_projection import project_slices


def select_projected_tiles(
    hidden: torch.Tensor,
    transposed: torch.Tensor,
    tile: torch.Tensor,
    temperatures: torch.Tensor,
    scratch: MCarryTopKScratch,
    candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    counts: torch.Tensor,
    *,
    full: torch.Tensor | None = None,
    unit_temperature: bool = False,
    order: tuple[int, ...] | None = None,
    allow_inplace_flash: bool = False,
    require_flash: bool = False,
) -> None:
    """Preserve GEMM shapes, output strides and the streaming reduction tree."""
    if full is not None and not unit_temperature:
        raise ValueError("Buffered projection requires unit_temperature=True")
    rows = hidden.shape[0]
    k = scratch.top_k
    for index, (start, part) in enumerate(project_slices(hidden, transposed, tile, order=order)):
        if full is None:
            stream_slice(
                part,
                temperatures,
                k,
                scratch,
                rows,
                tile_offset=start // LOCAL_TILE_SIZE,
                first=index == 0,
                allow_inplace_flash=allow_inplace_flash,
                require_flash=require_flash,
            )
        else:
            # Writing the GEMM straight into this view would change its stride.
            full[:, start : start + part.shape[1]].copy_(part)
    if full is None:
        repair_emit(rows, k, scratch, *candidates, counts)
    else:
        unconstrained_topk_mcap_out(
            full,
            temperatures,
            k,
            scratch,
            *candidates,
            counts,
            unit_temperature=unit_temperature,
            require_flash=require_flash,
            streaming=True,
        )


def buffered_logits(storage: torch.Tensor, rows: int, cols: int, vocab: int) -> torch.Tensor:
    # The first rows * cols elements are the original compact GEMM destination.
    return storage.view(-1)[rows * cols : rows * (cols + vocab)].view(rows, vocab)
