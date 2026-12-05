# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from vllm_gr.ops.cuda.bundle import CudaOpsBundle, probe

if TYPE_CHECKING:
    from vllm_gr.ops.cuda.beam_selection import (
        BeamSelectionScratch,
        allocate_beam_selection_scratch,
        beam_search_group_cuda,
        beam_search_group_cuda_out,
        beam_search_rec_final_select_cuda,
        beam_search_rec_final_select_cuda_out,
        beam_selection_scratch_slots,
    )
    from vllm_gr.ops.cuda.rec_constrained_topk import (
        MAX_TOP_K,
        rec_constrained_topk_cuda,
        rec_constrained_topk_cuda_out,
    )
    from vllm_gr.ops.cuda.unconstrained_topk import (
        UnconstrainedTopKScratch,
        allocate_unconstrained_topk_scratch,
        unconstrained_topk_out,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BeamSelectionScratch": ("vllm_gr.ops.cuda.beam_selection", "BeamSelectionScratch"),
    "MAX_TOP_K": ("vllm_gr.ops.cuda.rec_constrained_topk", "MAX_TOP_K"),
    "UnconstrainedTopKScratch": (
        "vllm_gr.ops.cuda.unconstrained_topk",
        "UnconstrainedTopKScratch",
    ),
    "allocate_beam_selection_scratch": (
        "vllm_gr.ops.cuda.beam_selection",
        "allocate_beam_selection_scratch",
    ),
    "allocate_unconstrained_topk_scratch": (
        "vllm_gr.ops.cuda.unconstrained_topk",
        "allocate_unconstrained_topk_scratch",
    ),
    "beam_search_group_cuda": ("vllm_gr.ops.cuda.beam_selection", "beam_search_group_cuda"),
    "beam_search_group_cuda_out": (
        "vllm_gr.ops.cuda.beam_selection",
        "beam_search_group_cuda_out",
    ),
    "beam_search_rec_final_select_cuda": (
        "vllm_gr.ops.cuda.beam_selection",
        "beam_search_rec_final_select_cuda",
    ),
    "beam_search_rec_final_select_cuda_out": (
        "vllm_gr.ops.cuda.beam_selection",
        "beam_search_rec_final_select_cuda_out",
    ),
    "beam_selection_scratch_slots": (
        "vllm_gr.ops.cuda.beam_selection",
        "beam_selection_scratch_slots",
    ),
    "rec_constrained_topk_cuda": (
        "vllm_gr.ops.cuda.rec_constrained_topk",
        "rec_constrained_topk_cuda",
    ),
    "rec_constrained_topk_cuda_out": (
        "vllm_gr.ops.cuda.rec_constrained_topk",
        "rec_constrained_topk_cuda_out",
    ),
    "unconstrained_topk_out": ("vllm_gr.ops.cuda.unconstrained_topk", "unconstrained_topk_out"),
}

__all__ = [
    "BeamSelectionScratch",
    "CudaOpsBundle",
    "MAX_TOP_K",
    "UnconstrainedTopKScratch",
    "allocate_beam_selection_scratch",
    "allocate_unconstrained_topk_scratch",
    "beam_search_group_cuda",
    "beam_search_group_cuda_out",
    "beam_search_rec_final_select_cuda",
    "beam_search_rec_final_select_cuda_out",
    "beam_selection_scratch_slots",
    "probe",
    "rec_constrained_topk_cuda",
    "rec_constrained_topk_cuda_out",
    "unconstrained_topk_out",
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
