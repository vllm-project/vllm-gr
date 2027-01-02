# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend device availability checks shared by host and device test modules."""

import pytest
import torch


def require_npu(*, allow_module_level: bool = False) -> None:
    """Skip only when the optional Ascend runtime or device is unavailable."""
    try:
        import torch_npu  # noqa: F401
    except (ImportError, RuntimeError) as exc:
        pytest.skip(f"torch-npu is not installed: {exc}", allow_module_level=allow_module_level)
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable", allow_module_level=allow_module_level)


def require_ascend_950() -> None:
    """Require the Ascend 950 kernels on a supported device."""
    require_npu()
    from vllm_gr.platforms.npu.soc import ASCEND_950_SOC

    if torch.npu.get_soc_version() != ASCEND_950_SOC:
        pytest.skip("This kernel requires Ascend 950")
