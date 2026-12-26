# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""vllm-gr operator namespace."""

from __future__ import annotations

import sys
from collections.abc import Callable
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from threading import RLock, local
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
    "register_torch_ops",
    "select_unshared_kv",
]


_FINDER_LOCK = RLock()


def _torch_library_ready() -> bool:
    """Return True when ``torch`` can safely register ``torch.ops.vllm_gr.*``."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    library = getattr(torch_mod, "library", None)
    if not callable(getattr(library, "Library", None)):
        return False
    if _torch_is_initializing() and getattr(torch_mod, "_C", None) is not None:
        return (
            getattr(torch_mod, "ops", None) is not None
            and getattr(torch_mod, "jit", None) is not None
        )
    return True


def _torch_is_initializing() -> bool:
    """Return True when another thread is currently executing ``import torch``."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    spec = getattr(torch_mod, "__spec__", None)
    return bool(getattr(spec, "_initializing", False))


def _remove_deferred_torch_ops_finder() -> None:
    """Remove any installed deferred Torch operator registration finder."""
    with _FINDER_LOCK:
        sys.meta_path[:] = [
            finder for finder in sys.meta_path if not isinstance(finder, _DeferredTorchOpsFinder)
        ]


class _DeferredTorchOpsFinder(MetaPathFinder):
    """One-shot finder that registers ``torch.ops.vllm_gr.*`` when ``torch`` becomes ready.

    Keeps ``import vllm_gr.ops`` hardware- and Torch-free while preserving
    automatic operator registration both when ``import vllm_gr.ops`` precedes
    ``import torch`` and when another thread is concurrently creating or
    executing ``torch``.
    """

    def __init__(self) -> None:
        self._state = local()

    def _wrap_spec(self, spec: ModuleSpec, *, is_torch_library: bool = False) -> ModuleSpec:
        if spec.loader is None:
            return spec
        orig_loader = spec.loader
        orig_exec_attr: Any = getattr(orig_loader, "exec_module", None)
        if not callable(orig_exec_attr):
            return spec
        orig_exec: Callable[[ModuleType], Any] = orig_exec_attr

        class _TorchRegistrationLoader(Loader):
            def __getattr__(self, attr: str) -> Any:
                return getattr(orig_loader, attr)

            def create_module(self, mod_spec: ModuleSpec) -> Any:
                create = getattr(orig_loader, "create_module", None)
                return create(mod_spec) if callable(create) else None

            def exec_module(self, module: ModuleType) -> None:
                if not is_torch_library:
                    _remove_deferred_torch_ops_finder()
                module.__loader__ = orig_loader
                if module.__spec__ is not None:
                    module.__spec__.loader = orig_loader
                try:
                    orig_exec(module)
                except BaseException:
                    if not is_torch_library:
                        _install_deferred_torch_ops_finder()
                    raise
                if is_torch_library:
                    torch_mod = sys.modules.get("torch")
                    if (
                        torch_mod is not None
                        and not hasattr(torch_mod, "library")
                        and callable(getattr(module, "Library", None))
                    ):
                        setattr(torch_mod, "library", module)
                if "vllm_gr.ops.onerec_decode" not in sys.modules and _torch_library_ready():
                    register_torch_ops()

        spec.loader = _TorchRegistrationLoader()
        return spec

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> ModuleSpec | None:
        del path, target
        if getattr(self._state, "in_find", False):
            return None
        if fullname == "torch":
            self._state.in_find = True
            try:
                spec = find_spec("torch")
            finally:
                self._state.in_find = False
            if spec is None:
                return None
            return self._wrap_spec(spec)
        if fullname.startswith("torch."):
            if _torch_library_ready():
                _remove_deferred_torch_ops_finder()
                if "vllm_gr.ops.onerec_decode" not in sys.modules:
                    register_torch_ops()
                return None
            if fullname == "torch.library":
                self._state.in_find = True
                try:
                    spec = find_spec(fullname)
                finally:
                    self._state.in_find = False
                if spec is None:
                    return None
                return self._wrap_spec(spec, is_torch_library=True)
        return None


def _install_deferred_torch_ops_finder() -> None:
    with _FINDER_LOCK:
        if any(isinstance(finder, _DeferredTorchOpsFinder) for finder in sys.meta_path):
            return
        sys.meta_path.insert(0, _DeferredTorchOpsFinder())


def register_torch_ops() -> None:
    """Register ``torch.ops.vllm_gr.*`` custom operators idempotently.

    ``import vllm_gr.ops`` stays hardware- and Torch-free when ``torch`` has not
    been imported yet. Operators register automatically once ``torch`` is
    imported (in any order or concurrently), or immediately when calling this
    helper.
    """
    _remove_deferred_torch_ops_finder()
    import_module("vllm_gr.ops.onerec_decode")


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
if _torch_library_ready():
    register_torch_ops()
elif "torch" not in sys.modules or _torch_is_initializing():
    _install_deferred_torch_ops_finder()
    if _torch_library_ready():
        register_torch_ops()
elif _torch_library_ready():
    register_torch_ops()
