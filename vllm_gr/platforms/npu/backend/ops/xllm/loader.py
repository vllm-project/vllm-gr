# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Shared lazy loader for the xLLM Ascend operator binding."""

from __future__ import annotations

import ctypes
from importlib import import_module
from types import ModuleType

REQUIRED_OPS = (
    "cache_unshared_kv",
    "x_attention",
    "select_unshared_kv",
    "beam_search_group",
    "beam_search_rec_final_select",
    "rec_constrained_topk",
)


def load_xllm_ops() -> None:
    """Best-effort preload for installations exposing a separate xLLM library."""
    try:
        ctypes.CDLL("libxllm_ops.so", mode=ctypes.RTLD_GLOBAL)
    except OSError:
        # The CANN OPP package may instead resolve its library via the binding.
        pass


def custom_ops() -> ModuleType | None:
    """Resolve the Python binding without compiling an extension at runtime."""
    try:
        return import_module("custom_ops_lib")
    except (ImportError, OSError):
        load_xllm_ops()
        try:
            return import_module("custom_ops_lib")
        except (ImportError, OSError):
            return None


def has_op(name: str) -> bool:
    module = custom_ops()
    return module is not None and callable(getattr(module, name, None))


def require_ops(*names: str) -> ModuleType:
    module = custom_ops()
    if module is None:
        raise RuntimeError("Ascend requires the xLLM custom_ops_lib binding and CANN operators")
    missing = [name for name in names if not callable(getattr(module, name, None))]
    if missing:
        raise RuntimeError(f"xLLM custom_ops_lib does not export {', '.join(missing)}")
    return module
