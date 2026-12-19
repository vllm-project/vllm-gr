# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""vllm-gr operator namespace."""

from __future__ import annotations

import sys
from importlib import import_module
from types import ModuleType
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


def _build_module_exports(
    lazy_exports: dict[str, tuple[str, str]],
) -> dict[str, tuple[tuple[str, str], ...]]:
    grouped: dict[str, list[tuple[str, str]]] = {}
    for export_name, (module_name, attr_name) in lazy_exports.items():
        grouped.setdefault(module_name, []).append((export_name, attr_name))
    return {module_name: tuple(items) for module_name, items in grouped.items()}


_MODULE_EXPORTS: dict[str, tuple[tuple[str, str], ...]] = _build_module_exports(_LAZY_EXPORTS)


def _populate_module_exports(
    package: ModuleType,
    module_name: str,
    module: ModuleType,
) -> None:
    """Populate missing or colliding-module exports without clobbering explicit overrides."""
    pkg_dict = package.__dict__
    for export_name, attr_name in _MODULE_EXPORTS.get(module_name, ()):
        if not hasattr(module, attr_name):
            continue
        existing = pkg_dict.get(export_name)
        if export_name in pkg_dict and not (
            isinstance(existing, ModuleType) and existing.__name__ == module_name
        ):
            continue
        ModuleType.__setattr__(package, export_name, getattr(module, attr_name))


class _LazyOpsPackage(ModuleType):
    """Preserve callable package exports when colliding submodules are imported."""

    def __setattr__(self, name: str, value: Any) -> None:
        target = _LAZY_EXPORTS.get(name)
        if (
            target is not None
            and isinstance(value, ModuleType)
            and value.__name__ == target[0]
            and hasattr(value, target[1])
        ):
            _populate_module_exports(self, value.__name__, value)
            return
        super().__setattr__(name, value)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name)
    package = sys.modules[__name__]
    _populate_module_exports(package, module_name, module)
    if name in package.__dict__:
        return package.__dict__[name]
    value = getattr(module, attr_name)
    ModuleType.__setattr__(package, name, value)
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


sys.modules[__name__].__class__ = _LazyOpsPackage
