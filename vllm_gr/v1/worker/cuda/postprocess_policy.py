# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Startup planning for the CUDA Beam Decode projection workspace."""

import math
from typing import Any

import torch

from vllm_gr.config.models import DeploymentOptions


def projection_budget(runner: Any, device: torch.device, settings: DeploymentOptions) -> int:
    """Match vLLM's automatic or fixed KV sizing before applying the GR cap."""
    free, total = torch.accelerator.get_memory_info(device)
    cache = getattr(runner.vllm_config, "cache_config", None)
    reserved = getattr(cache, "kv_cache_memory_bytes", None)
    if not reserved:
        # CacheConfig resolves an omitted utilization according to the KV mode.
        utilization = getattr(cache, "resolved_gpu_memory_utilization", None)
        if utilization is None:
            utilization = getattr(cache, "gpu_memory_utilization", None) or 1.0
        reserved = total - math.ceil(total * utilization)
    budget = max(0, free - reserved)
    limit = settings.projection_limit_bytes
    if limit is None or settings.decode_projection_budget_mb == 0:
        return budget
    return min(budget, limit)


def check_projection_budget(required: int, budget: int) -> None:
    """Changing a GEMM dimension to fit memory can change BF16 rounding."""
    if required > budget:
        minimum_mib = (required + 2**20 - 1) // 2**20
        raise ValueError(
            f"Bitwise-compatible CUDA Decode projection requires at least {required} bytes "
            f"({minimum_mib} whole MiB), but the budget is {budget} bytes. "
            "Check available GPU memory and gr.decode_projection_budget_mb."
        )


def reserve_decode_logits(
    weight: torch.Tensor,
    batches: tuple[int, ...],
    width: int,
    settings: DeploymentOptions,
    budget: int,
    *,
    wide_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Plan the largest full or sliced projection, preserving the GEMM geometry."""
    from vllm_gr.v1.worker.cuda.head_projection import SLICE_AUTO, head_slice_plan

    vocab = weight.shape[0]
    max_rows = max(batches) * width
    itemsize = weight.element_size()
    min_rows = settings.head_slice_min_rows
    if max_rows < min_rows:
        shape: tuple[int, ...] = (max_rows, vocab)
        elements = max_rows * vocab
    else:
        # A request can override the width at every step. The largest allocation
        # can occur just below the slicing threshold, even at a smaller batch.
        elements = 0
        tile_budget = int(settings.head_slice_max_mb * 2**20)
        for batch in batches:
            for input_width in range(1, width + 1):
                rows = batch * input_width
                sliced, cols = head_slice_plan(
                    rows, vocab, itemsize, SLICE_AUTO, min_rows, tile_budget
                )
                elements = max(elements, rows * (cols if sliced else vocab))
        shape = (elements,)
    if wide_logits is not None and wide_logits.numel() >= elements:
        # Flash-wide can already project directly into its prewarmed destination.
        # Its storage has already been deducted from the free-memory snapshot.
        limit = settings.projection_limit_bytes
        if limit is not None and settings.decode_projection_budget_mb != 0:
            check_projection_budget(wide_logits.nbytes, limit)
        return wide_logits
    check_projection_budget(elements * itemsize, budget)
    if elements > 1 << 31:
        raise ValueError("CUDA Decode logits exceed the signed 32-bit kernel offset range")
    return weight.new_empty(shape)
