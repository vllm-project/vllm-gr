# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""TorchNPU allocator metrics for native vLLM memory budgeting."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable

import torch
from vllm.utils.mem_utils import MemorySnapshot


def release_accelerator_memory() -> None:
    if torch.npu.is_initialized():
        torch.npu.synchronize()
        torch.npu.empty_cache()


def npu_memory_snapshot(device: torch.device) -> MemorySnapshot:
    # TorchNPU 2.10's allocator is not a torch.accelerator DeviceAllocator.
    # Reuse the native record without its generic accelerator measurement.
    snapshot = MemorySnapshot(device=device, auto_measure=False)
    stats = torch.npu.memory_stats(device)
    snapshot.torch_peak = stats["allocated_bytes.all.peak"]
    snapshot.torch_allocated = stats["allocated_bytes.all.current"]
    snapshot.free_memory, snapshot.total_memory = torch.npu.mem_get_info(device)
    snapshot.cuda_memory = snapshot.total_memory - snapshot.free_memory
    snapshot.torch_memory = torch.npu.memory_reserved(device)
    snapshot.non_torch_memory = snapshot.cuda_memory - snapshot.torch_memory
    snapshot.timestamp = time.time()
    return snapshot


def profile_non_kv_memory(
    baseline: MemorySnapshot, device: torch.device, profile_run: Callable[[], None]
) -> int:
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats(device)
    profile_run()
    torch.npu.synchronize(device)
    gc.collect()
    torch.npu.empty_cache()
    after = npu_memory_snapshot(device)
    # vLLM 0.34 uses actual device consumption plus transient allocator
    # peak headroom, avoiding double-counting persistent weight allocations.
    consumed = baseline.free_memory - after.free_memory
    peak_headroom = after.torch_peak - after.torch_allocated
    return consumed + peak_headroom
