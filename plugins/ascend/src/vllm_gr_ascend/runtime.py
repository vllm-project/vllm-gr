# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compatibility checks for the first independent Ascend runtime stack."""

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
    if cann.split("_", 1)[0] != "9.3.0":
        raise RuntimeError(f"Ascend requires CANN 9.3.0, found {cann or 'unknown'}")
    if not torch.npu.is_available():
        raise RuntimeError("No Ascend NPU is available")
    if not torch.distributed.is_backend_available("hccl"):
        raise RuntimeError("The Ascend runtime does not provide the HCCL backend")
    return {"platform": "ascend", "cann": cann, **{name: actual for name, actual, _ in versions}}


def check_device() -> None:
    """Validate the bound device against the supported A2 hardware family."""
    import torch

    # SoC codes for the A2 family in the reference Ascend hardware table.
    soc = torch.npu.get_soc_version()
    if not 220 <= soc <= 225:
        raise RuntimeError(f"The independent Ascend backend requires A2, found SoC {soc}")
