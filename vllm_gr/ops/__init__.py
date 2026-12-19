# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""vllm-gr operator namespace."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm_gr.ops.cache_unshared_kv import cache_unshared_kv, cache_unshared_kv_torch
    from vllm_gr.ops.onerec_decode import (
        _beam_search_group_torch,
        _beam_search_rec_final_select_torch,
        _select_unshared_kv_torch,
        beam_search_group,
        beam_search_rec_final_select,
        select_unshared_kv,
    )
    from vllm_gr.ops.rec_constrained_topk import (
        rec_constrained_topk,
        rec_constrained_topk_torch,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "_beam_search_group_torch": ("vllm_gr.ops.onerec_decode", "_beam_search_group_torch"),
    "_beam_search_rec_final_select_torch": (
        "vllm_gr.ops.onerec_decode",
        "_beam_search_rec_final_select_torch",
    ),
    "_select_unshared_kv_torch": ("vllm_gr.ops.onerec_decode", "_select_unshared_kv_torch"),
    "beam_search_group": ("vllm_gr.ops.onerec_decode", "beam_search_group"),
    "beam_search_rec_final_select": (
        "vllm_gr.ops.onerec_decode",
        "beam_search_rec_final_select",
    ),
    "cache_unshared_kv": ("vllm_gr.ops.cache_unshared_kv", "cache_unshared_kv"),
    "cache_unshared_kv_torch": ("vllm_gr.ops.cache_unshared_kv", "cache_unshared_kv_torch"),
    "rec_constrained_topk": ("vllm_gr.ops.rec_constrained_topk", "rec_constrained_topk"),
    "rec_constrained_topk_torch": (
        "vllm_gr.ops.rec_constrained_topk",
        "rec_constrained_topk_torch",
    ),
    "select_unshared_kv": ("vllm_gr.ops.onerec_decode", "select_unshared_kv"),
}

__all__ = [
    "_beam_search_group_torch",
    "_beam_search_rec_final_select_torch",
    "_select_unshared_kv_torch",
    "beam_search_group",
    "beam_search_rec_final_select",
    "cache_unshared_kv",
    "cache_unshared_kv_torch",
    "rec_constrained_topk",
    "rec_constrained_topk_torch",
    "select_unshared_kv",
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
