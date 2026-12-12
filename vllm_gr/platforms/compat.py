# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Version checks for the runtimes supported by vLLM-GR."""

from __future__ import annotations

import logging
from importlib import metadata

# Exact versions supported by the in-tree integrations. The CI resolver reads
# these literals without importing the target checkout.
SUPPORTED_VLLM_VERSION = "0.34.0"
SUPPORTED_VLLM_ASCEND_VERSION = "0.34.0rc1"
SUPPORTED_TRITON_ASCEND_VERSION = "3.6.0.post2"
#: ROCm builds vLLM from source; accept the 0.34.0 release tag and its local ROCm suffix.
SUPPORTED_ROCM_VLLM_VERSION_RANGE = ">=0.34.0,<=0.34.0"

_MLU_OFFICIAL_OPS = "1.15.1+torch2.14.0"
_MLU_PROVISIONAL_OPS = "1.14.1+torch2.14.0"
_MLU_RUNTIME_VERSIONS = {
    "vllm": ("0.33.0+mlu0.18.0.pt214",),
    "vllm-mlu": ("0.18.0+vllm0.33.0.pt214",),
    "torch": ("2.14.0+cpu",),
    "torch-mlu": ("1.35.1+torch2.14.0",),
    "triton": ("3.4.0+mlu2.1.4",),
    "torch_mlu_ops": (_MLU_OFFICIAL_OPS, _MLU_PROVISIONAL_OPS),
}

logger = logging.getLogger(__name__)


def installed_version(distribution: str) -> str | None:
    """Read distribution metadata without importing its runtime modules."""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def require_runtime_version(distribution: str, required: str) -> str:
    """Require an exact public runtime version and retain its local suffix."""
    installed = installed_version(distribution)
    if installed is None:
        raise RuntimeError(
            f"vllm-gr requires {distribution} to be installed before runtime initialization"
        )
    # Match the CI resolver's public version comparison for built-in pins.
    if installed.partition("+")[0] != required:
        raise RuntimeError(
            f"Unsupported {distribution} version: found {installed}, required {required}."
        )
    return installed


def check_vllm_runtime() -> dict[str, str]:
    """Check the vLLM runtime supported by vllm-gr."""
    return {"vllm": require_runtime_version("vllm", SUPPORTED_VLLM_VERSION)}


def check_vllm_runtime_range(specifier: str) -> dict[str, str]:
    """Check that the installed vLLM public version is inside ``specifier``."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    installed = installed_version("vllm")
    if installed is None:
        raise RuntimeError("vllm-gr requires vllm to be installed before runtime initialization")
    if not SpecifierSet(specifier, prereleases=True).contains(Version(installed.partition("+")[0])):
        raise RuntimeError(f"Unsupported vllm version: found {installed}, required {specifier}.")
    return {"vllm": installed}


def check_mlu_runtime() -> dict[str, str]:
    """Validate the complete local versions of the prepared Cambricon runtime."""
    report = {}
    for distribution, supported in _MLU_RUNTIME_VERSIONS.items():
        version = installed_version(distribution)
        if version is None or version not in supported:
            expected = ", ".join(supported)
            raise RuntimeError(
                f"MLU GR requires {distribution} build {expected}. Found {version!r}."
            )
        report[distribution] = version

    if report["torch_mlu_ops"] == _MLU_PROVISIONAL_OPS:
        logger.warning(
            "Using provisional MLU P1 torch_mlu_ops %s. The vendor target is %s.",
            _MLU_PROVISIONAL_OPS,
            _MLU_OFFICIAL_OPS,
        )
    return report
