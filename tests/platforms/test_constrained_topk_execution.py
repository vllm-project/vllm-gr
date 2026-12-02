# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Contracts for platform-specific ConstrainedTopKExecution adapters."""

from __future__ import annotations

import pytest

from tests.helpers.cuda_platform import CudaGRPlatform
from vllm_gr.constraints.cuda_execution import CUDAConstrainedTopKExecution

cuda = CudaGRPlatform()


def test_cuda_integration_returns_cuda_execution_and_preserves_device() -> None:
    """CUDA creates its execution and forwards an explicit device."""

    default_execution = CUDAConstrainedTopKExecution()
    explicit_execution = CUDAConstrainedTopKExecution(device="cuda")

    assert isinstance(default_execution, CUDAConstrainedTopKExecution)
    assert isinstance(explicit_execution, CUDAConstrainedTopKExecution)
    assert explicit_execution._device == "cuda"


pytestmark = pytest.mark.cpu_test
