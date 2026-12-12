# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""NPU operator namespace.

The xLLM bindings and their CANN operators are built against the Ascend
runtime selected by the NPU image.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from vllm_gr.ops.npu.bundle import NpuOpsBundle, probe

if TYPE_CHECKING:
    from vllm_gr.ops.npu.beam_ops import (
        beam_search_group,
        beam_search_rec_final_select,
        cache_unshared_kv,
    )
    from vllm_gr.ops.npu.beam_ops import is_available as beam_ops_npu_available
    from vllm_gr.ops.npu.beam_ops import (
        select_unshared_kv,
        x_attention,
    )
    from vllm_gr.ops.npu.rec_constrained_topk import (
        is_available as rec_constrained_topk_npu_available,
    )
    from vllm_gr.ops.npu.rec_constrained_topk import (
        rec_constrained_topk_npu,
        resolve_rec_constrained_topk_npu,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "beam_ops_npu_available": ("vllm_gr.ops.npu.beam_ops", "is_available"),
    "beam_search_group": ("vllm_gr.ops.npu.beam_ops", "beam_search_group"),
    "beam_search_rec_final_select": (
        "vllm_gr.ops.npu.beam_ops",
        "beam_search_rec_final_select",
    ),
    "cache_unshared_kv": ("vllm_gr.ops.npu.beam_ops", "cache_unshared_kv"),
    "rec_constrained_topk_npu": (
        "vllm_gr.ops.npu.rec_constrained_topk",
        "rec_constrained_topk_npu",
    ),
    "rec_constrained_topk_npu_available": (
        "vllm_gr.ops.npu.rec_constrained_topk",
        "is_available",
    ),
    "resolve_rec_constrained_topk_npu": (
        "vllm_gr.ops.npu.rec_constrained_topk",
        "resolve_rec_constrained_topk_npu",
    ),
    "select_unshared_kv": ("vllm_gr.ops.npu.beam_ops", "select_unshared_kv"),
    "x_attention": ("vllm_gr.ops.npu.beam_ops", "x_attention"),
}

__all__ = [
    "NpuOpsBundle",
    "beam_ops_npu_available",
    "beam_search_group",
    "beam_search_rec_final_select",
    "cache_unshared_kv",
    "probe",
    "rec_constrained_topk_npu",
    "rec_constrained_topk_npu_available",
    "resolve_rec_constrained_topk_npu",
    "select_unshared_kv",
    "x_attention",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
