# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native vLLM platform plugin for the independent Ascend backend."""

import os


def register() -> str | None:
    """Discover an explicitly selected NPU without binding a device."""
    if "vllm_gr_ascend" not in os.environ.get("VLLM_PLUGINS", "").split(","):
        return None
    try:
        import torch_npu  # noqa: F401 - registers torch.npu
    except ModuleNotFoundError as exc:
        if exc.name == "torch_npu":
            return None
        raise

    import torch

    if torch.npu.device_count() > 0:
        return "vllm_gr.platforms.npu.platform.AscendPlatform"
    return None
