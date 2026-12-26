# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA side of the tuned kernel config lookup: table location and device identity."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

# Built-in tables: tuned_configs/<kernel>/<shape>,device_name=<device>.json
TUNED_CONFIG_DIR = Path(__file__).with_name("tuned_configs")


@functools.cache
def _device_name(index: int) -> str:
    return torch.cuda.get_device_name(index).replace(" ", "_")


def cuda_device_name(device: torch.device) -> str:
    """Return the table name of ``device``, e.g. ``NVIDIA_H100_NVL``."""

    index = device.index if device.index is not None else torch.accelerator.current_device_index()
    return _device_name(index)


__all__ = ["TUNED_CONFIG_DIR", "cuda_device_name"]
