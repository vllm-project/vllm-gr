# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compatibility checks for the first independent Ascend runtime stack."""

import os
from functools import wraps

from packaging.version import Version


def check_runtime() -> dict[str, str]:
    import torch
    import torch_npu
    import vllm
    from torch_npu.utils import get_cann_version

    versions = (
        ("vLLM", vllm.__version__, "0.34.0"),
        ("Torch", torch.__version__, "2.10.0"),
        ("torch-npu", torch_npu.__version__, "2.10.0.post7"),
    )
    for name, actual, expected in versions:
        if Version(actual).public != expected:
            raise RuntimeError(f"Ascend requires {name} {expected}, found {actual}")

    cann = get_cann_version("CANN")
    if not cann or cann.split("_", 1)[0] != "9.3.0":
        raise RuntimeError(f"Ascend requires CANN 9.3.0, found {cann or 'unknown'}")
    if not torch.npu.is_available():
        raise RuntimeError("No Ascend NPU is available")
    if not torch.distributed.is_backend_available("hccl"):
        raise RuntimeError("The Ascend runtime does not provide the HCCL backend")
    return {"platform": "ascend", "cann": cann, **{name: actual for name, actual, _ in versions}}


def is_a2_soc(soc: int) -> bool:
    return 220 <= soc <= 225


def check_device() -> None:
    """Validate the bound device against A2 or Ascend 950 hardware."""
    import torch

    # SoC codes for the A2 family in the reference Ascend hardware table.
    soc = torch.npu.get_soc_version()
    if not (is_a2_soc(soc) or soc == 260):
        raise RuntimeError(f"The independent Ascend backend requires A2 or 950, found SoC {soc}")


def install_npu_allocator_compat() -> bool:
    """Route the native Torch allocator cleanup through TorchNPU's allocator.

    TorchNPU 2.10's private-use allocator does not implement DeviceAllocator,
    which vLLM 0.34 calls through torch.accelerator during shutdown.
    """
    import torch

    original = torch.accelerator.empty_cache
    if getattr(original, "_gr_ascend_allocator_compat", False) is True:
        return False

    @wraps(original)
    def empty_cache() -> None:
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is not None and accelerator.type == "npu":
            torch.npu.empty_cache()
        else:
            original()

    setattr(empty_cache, "_gr_ascend_allocator_compat", True)
    torch.accelerator.empty_cache = empty_cache
    return True


def check_triton_environment(report):
    from vllm_gr.platforms.compat import (
        SUPPORTED_TRITON_ASCEND_VERSION,
        require_runtime_version,
    )

    try:
        from vllm.triton_utils.importing import HAS_TRITON, backends
    except ImportError as error:
        raise RuntimeError("Install the native Triton-Ascend overlay after Triton") from error
    report["triton-ascend"] = require_runtime_version(
        "triton-ascend", SUPPORTED_TRITON_ASCEND_VERSION
    )
    backend = backends.get("ascend")
    if backend is None:
        raise RuntimeError("The active Triton installation lacks the Ascend backend")
    if not HAS_TRITON or backend.driver is None or not backend.driver.is_active():
        raise RuntimeError("Triton requires an active Ascend driver")
    return report


def prepare_runtime() -> tuple[int, int]:
    """Return the number of applied patches and the worker cleanup timeout in seconds."""
    from .spawn_patch import apply_npu_spawn_patch

    # A zero request drain timeout still needs a process cleanup window.
    # The vLLM 0.34 API server reads this override before joining EngineCore.
    key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    value = os.environ.get(key, "").strip() or "15"
    if not value.isdecimal():
        raise ValueError(f"{key} must be a non-negative integer")
    os.environ[key] = value
    timeout = int(value)
    return int(apply_npu_spawn_patch()) + int(install_npu_allocator_compat()), timeout
