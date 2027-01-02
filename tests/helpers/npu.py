# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend test helpers shared by host and device test modules."""

import pytest
import torch


def force_in_process_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm import envs

    # setattr would read the lazy default via envs.__getattr__ and restore it
    # as a module attribute, masking later changes to the environment.
    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", False)


def require_npu(*, allow_module_level: bool = False) -> None:
    """Skip only when the optional Ascend runtime or device is unavailable."""
    try:
        import torch_npu  # noqa: F401
    except (ImportError, RuntimeError) as exc:
        pytest.skip(f"torch-npu is not installed: {exc}", allow_module_level=allow_module_level)
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable", allow_module_level=allow_module_level)
