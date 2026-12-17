# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared Triton dispatch for fixed-width CUDA Beam kernels."""

from typing import Any


def run_beam_kernel(
    kernel: Any, *args: Any, grid: tuple[int, ...], warmup: bool, **kwargs: Any
) -> None:
    """Use identical specialization inputs for startup and serving."""
    compiled = kernel.run(*args, grid=grid, warmup=warmup, **kwargs)
    if warmup:
        # Compilation alone leaves the CUDA module unloaded. Resolving the
        # public launcher loads it without executing against session storage.
        _ = compiled.run
