# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Runtime and kernel eligibility policy for the GR Ascend distribution."""

from vllm_ascend_native.runtime import runtime
from vllm_ascend_native.runtime.soc import supports_first_slot_reorder
from vllm_gr.platforms import compat


def check_runtime() -> dict[str, str]:
    import torch
    import torch_npu
    import vllm
    from torch_npu.utils import get_cann_version

    versions = (
        ("vLLM", vllm.__version__, compat.SUPPORTED_VLLM_VERSION),
        ("Torch", torch.__version__, compat.SUPPORTED_NPU_TORCH_VERSION),
        ("torch-npu", torch_npu.__version__, compat.SUPPORTED_TORCH_NPU_VERSION),
    )
    for name, actual, expected in versions:
        if not compat.matches_public_version(actual, expected):
            raise RuntimeError(f"Ascend requires {name} {expected}, found {actual}")

    cann = get_cann_version("CANN")
    if not cann or cann.split("_", 1)[0] != compat.SUPPORTED_CANN_VERSION:
        raise RuntimeError(
            f"Ascend requires CANN {compat.SUPPORTED_CANN_VERSION}, found {cann or 'unknown'}"
        )
    runtime.check_runtime()
    return {"platform": "ascend", "cann": cann, **{name: actual for name, actual, _ in versions}}


def use_offline_beam_kernels(config) -> bool:
    """Check the execution mode. Each graph bank checks its own packed KV layout."""
    import torch
    from vllm import envs

    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import runtime_constraint_table
    from vllm_gr.v1.engine.core_client import building_gr_inproc_core

    model = getattr(config, "model_config", None)
    parallel = getattr(config, "parallel_config", None)
    if (
        # AsyncLLM and explicit SyncMPClient can both override the env default.
        not building_gr_inproc_core()
        or envs.VLLM_ENABLE_V1_MULTIPROCESSING
        or model is None
        or model.dtype != torch.bfloat16
        or model.quantization is not None
        or model.enforce_eager
        or getattr(parallel, "world_size", None) != 1
        or getattr(config, "lora_config", None) is not None
        or getattr(config, "speculative_config", None) is not None
    ):
        return False
    from .options import use_xllm_decision

    gr = GRConfig.from_vllm_config(config)
    table = runtime_constraint_table(gr)
    plan = gr.deployment
    return (
        gr.beam_graph_active
        and use_xllm_decision(gr)
        and gr.beam_max_decode_steps == 3
        and plan.beam_width == plan.candidate_width == (128, 128, 128)
        and plan.result_width in (None, 128)
        and table is not None
        and table.enabled
        and torch.npu.is_initialized()
        and supports_first_slot_reorder(torch.npu.get_soc_version())
    )


def check_triton_environment(report):
    from vllm_gr.platforms.compat import (
        SUPPORTED_TRITON_ASCEND_VERSION,
        require_runtime_version,
    )

    try:
        from vllm.triton_utils.importing import HAS_TRITON, backends
    except ImportError as error:
        raise RuntimeError("Install the native Triton-Ascend overlay after Triton") from error
    report["triton-ascend"] = require_runtime_version(
        "triton-ascend", SUPPORTED_TRITON_ASCEND_VERSION
    )
    backend = backends.get("ascend")
    if backend is None:
        raise RuntimeError("The active Triton installation lacks the Ascend backend")
    if not HAS_TRITON or backend.driver is None or not backend.driver.is_active():
        raise RuntimeError("Triton requires an active Ascend driver")
    report["triton-torch-launcher"] = (
        "Manual installs require docker/ascend/triton-torch-cxx20.patch "
        "for Torch 2.14 headers (not checked)"
    )
    return report
