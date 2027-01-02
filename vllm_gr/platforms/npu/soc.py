# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""SoC capabilities for the native Ascend backend."""

from functools import lru_cache

ASCEND_950_SOC = 260


def is_a2_soc(soc: int) -> bool:
    return 220 <= soc <= 225


def is_supported_soc(soc: int) -> bool:
    return is_a2_soc(soc) or soc == ASCEND_950_SOC


def supports_qwen35_dense(soc: int) -> bool:
    """Require a validated CANN causal convolution and recurrent state path."""
    return soc == ASCEND_950_SOC


@lru_cache(maxsize=None)
def get_vector_core_count(device_index: int) -> int:
    """Query Triton only after a worker has bound its NPU."""
    from vllm.triton_utils import triton

    properties = triton.runtime.driver.active.utils.get_device_properties(device_index)
    return int(properties["num_vectorcore"])
