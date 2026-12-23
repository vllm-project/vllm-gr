# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check the paired vendor runtime used by Cambricon."""

from ..compat import installed_version

_MLU_RUNTIME_VERSIONS = {
    "vllm": "0.34.0+mlu0.18.1.pt214",
    "vllm-mlu": "0.18.1+vllm0.34.0.pt214",
    "torch": "2.14.0+cpu",
    "torch-mlu": "1.35.1+torch2.14.0",
    "triton": "3.4.0+mlu2.1.4",
    "torch-mlu-ops": "1.15.1+torch2.14.0",
}


def check_mlu_runtime() -> dict[str, str]:
    """Validate the exact local versions of the prepared Cambricon runtime."""
    report = {}
    for distribution, expected in _MLU_RUNTIME_VERSIONS.items():
        version = installed_version(distribution)
        if version != expected:
            raise RuntimeError(
                f"MLU GR requires {distribution} build {expected}. Found {version!r}."
            )
        report[distribution] = version
    return report
