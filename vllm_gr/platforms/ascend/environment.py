# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check the vendor runtime used by Ascend."""

from importlib import import_module

from ..compat import (
    SUPPORTED_EXTERNAL_ASCEND_VLLM_VERSION,
    SUPPORTED_TRITON_ASCEND_VERSION,
    SUPPORTED_VLLM_ASCEND_VERSION,
    installed_version,
    require_runtime_version,
)


def check_ascend_environment(*, require_npu_platform: bool = False) -> dict[str, str]:
    """Check pinned package versions and the active Triton-Ascend backend.

    Checking the ``triton-ascend`` distribution alone is insufficient because
    the standard Triton wheel installs the same top-level ``triton`` package
    and can overwrite its files. Import the Ascend backend as the authoritative
    check of the module that Python will actually use.
    """
    # This provider still uses FullAttentionSpec and the pre-0.36 worker API.
    report = {"vllm": require_runtime_version("vllm", SUPPORTED_EXTERNAL_ASCEND_VLLM_VERSION)}
    report["vllm-ascend"] = require_runtime_version("vllm-ascend", SUPPORTED_VLLM_ASCEND_VERSION)

    report["triton-ascend"] = require_runtime_version(
        "triton-ascend", SUPPORTED_TRITON_ASCEND_VERSION
    )

    triton_module = None
    try:
        triton_module = import_module("triton")
        import_module("triton._C.libtriton.ascend")
    except Exception as exc:
        triton_origin = getattr(triton_module, "__file__", "unavailable")
        raise RuntimeError(
            "Triton-Ascend distribution is installed, but the active triton module "
            "does not provide triton._C.libtriton.ascend. This usually means the "
            "standard Triton wheel overwrote the shared triton package. "
            f"Active module: {triton_origin}. Reinstall triton-ascend "
            f"{SUPPORTED_TRITON_ASCEND_VERSION} after vllm and vllm-ascend."
        ) from exc

    report["triton-module"] = str(getattr(triton_module, "__file__", "unknown"))
    report["triton-ascend-backend"] = "available"

    report["triton"] = installed_version("triton") or "not installed"

    if require_npu_platform:
        from vllm.platforms import current_platform

        from .. import ascend_platform_plugin

        if ascend_platform_plugin() is None:
            raise RuntimeError(
                f"Ascend environment check requires the vLLM NPU platform, got {current_platform}"
            )
        report["platform"] = current_platform.device_type

    return report


def check_fla_runtime() -> dict[str, str]:
    """Validate the FLA wheel built for this vendor runtime and its GDN operators."""
    family = import_module("vllm_ascend.device.device_config").get_ascend_device_type().name
    distribution = f"flash-linear-attention-npu-{family.lower()}"
    version = require_runtime_version(distribution, "26.11.0.dev20261126")
    module = "fla_npu.ops.ascendc"
    try:
        ops = import_module(module)
        for name in ("causal_conv1d_fn", "causal_conv1d_update", "recurrent_gated_delta_rule"):
            getattr(ops, name)
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        raise RuntimeError(
            f"Cannot load the Ascend GDN operators from {module} ({distribution} {version}): {exc}"
        ) from exc
    return {distribution: version, module: "available"}
