# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native vLLM platform plugin for the independent Ascend backend."""


def register() -> str | None:
    """Discover an available NPU without binding a device or loading a runner."""
    try:
        import torch_npu  # noqa: F401 - registers torch.npu
    except ModuleNotFoundError as exc:
        if exc.name == "torch_npu":
            return None
        raise

    import torch

    if torch.npu.device_count() > 0:
        return "vllm_gr_ascend.platform.AscendPlatform"
    return None


def register_gr() -> str | None:
    """Discover the GR integration only after native vLLM selected Ascend."""
    from vllm.platforms import current_platform

    from .platform import AscendPlatform

    if isinstance(current_platform, AscendPlatform):
        return "vllm_gr_ascend.gr_platform.AscendGRPlatform"
    return None
