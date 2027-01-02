# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Lookup of offline-tuned kernel launch configurations.

A kernel declares a :class:`TunableKernel` with its parameter names, a default
config derived from the shape, and a validator. Tuned configs live in one JSON
file per kernel, shape and device, keyed by kernel batch size::

    <table_dir>/<kernel>/W=128,K=128,S=128,dtype=fp32,device_name=NVIDIA_H100_NVL.json
    {"spec_version": 1, "triton_version": "3.9.0", "timing": "eager",
     "1": {"LOCAL_TILE_SIZE": 512, ...}, "4": {...}}

Non-integer keys are metadata; only ``spec_version`` is checked. A batch
without its own entry uses the nearest tuned batch. A missing file, or a file
that fails validation, falls back to the default config, so tables can only
change launch parameters, never results or availability.

``GR_TUNED_CONFIG_DIR`` names an extra table root with the same
``<kernel>/<file>`` layout, searched before the built-in tables. It stays
outside the ``VLLM_`` namespace, which vLLM's environment validation rejects
for unregistered names.
"""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TypeVar

from vllm_gr.logger import init_logger

logger = init_logger(__name__)

_T = TypeVar("_T")

TUNED_CONFIG_DIR_ENV = "GR_TUNED_CONFIG_DIR"

Shape = Mapping[str, int | str]
KernelConfig = Mapping[str, int]


@dataclass(frozen=True)
class TunableKernel:
    """Declaration of a kernel whose launch parameters can be tuned offline.

    ``default`` returns a complete config for a shape and must reproduce the
    untuned launch. ``validate`` raises ``ValueError`` for a config that the
    launcher cannot run for that shape. ``spec_version`` changes whenever the
    meaning of a parameter changes, which invalidates existing tables.
    """

    name: str
    spec_version: int
    params: tuple[str, ...]
    default: Callable[[Shape], dict[str, int]]
    validate: Callable[[KernelConfig, Shape], None]
    table_dir: Path


def config_filename(shape: Shape, device_name: str) -> str:
    """Return the table filename for ``shape`` on ``device_name``."""

    fields = ",".join(f"{key}={value}" for key, value in shape.items())
    return f"{fields},device_name={device_name}.json"


def _table_paths(kernel: TunableKernel, filename: str) -> list[Path]:
    roots = [Path(root) for root in (os.environ.get(TUNED_CONFIG_DIR_ENV),) if root]
    return [root / kernel.name / filename for root in (*roots, kernel.table_dir)]


def _is_table(path: Path) -> bool:
    # ``Path.is_file`` raises for errors such as EACCES before Python 3.14; an
    # unreadable root is skipped like a missing one so later roots still apply.
    try:
        return path.is_file()
    except OSError as exc:
        logger.warning("Skipping inaccessible tuned config path %s: %s", path, exc)
        return False


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # ``json`` keeps the last of repeated keys, so file order would pick the entry.
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("table repeats a key")
    return data


def _parse_table(kernel: TunableKernel, shape: Shape, data: object) -> dict[int, KernelConfig]:
    if not isinstance(data, dict):
        raise TypeError("table must be a JSON object")
    # ``type`` check: JSON ``true`` and ``1.0`` compare equal to version 1.
    version = data.get("spec_version")
    if type(version) is not int or version != kernel.spec_version:
        raise ValueError(f"spec_version {version!r} does not match {kernel.spec_version}")
    table: dict[int, KernelConfig] = {}
    for key, entry in data.items():
        if not (key.isascii() and key.isdigit()):
            continue
        kernel_batch = int(key)
        if kernel_batch in table:
            raise ValueError(f"kernel batch {key!r} repeats batch {kernel_batch}")
        if kernel_batch < 1:
            raise ValueError(f"kernel batch {key!r} must be positive")
        if not isinstance(entry, dict) or set(entry) != set(kernel.params):
            raise ValueError(f"entry {key!r} must set exactly {list(kernel.params)}")
        if any(type(value) is not int for value in entry.values()):
            raise ValueError(f"entry {key!r} values must be integers")
        kernel.validate(entry, shape)
        table[kernel_batch] = MappingProxyType(dict(entry))
    if not table:
        raise ValueError("table has no kernel batch entries")
    return table


@functools.cache
def _load_table(
    kernel: TunableKernel, device_name: str, shape_items: tuple[tuple[str, int | str], ...]
) -> Mapping[int, KernelConfig]:
    shape = dict(shape_items)
    filename = config_filename(shape, device_name)
    path = next((path for path in _table_paths(kernel, filename) if _is_table(path)), None)
    if path is None:
        logger.debug("No tuned %s config %s; using defaults.", kernel.name, filename)
        return MappingProxyType({})
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        table = _parse_table(kernel, shape, data)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("Ignoring tuned %s config %s: %s", kernel.name, path, exc)
        return MappingProxyType({})
    logger.info("Using tuned %s config %s", kernel.name, path)
    return MappingProxyType(table)


def load_kernel_configs(
    kernel: TunableKernel, device_name: str, **shape: int | str
) -> Mapping[int, KernelConfig]:
    """Return the validated tuned table for ``shape``, keyed by kernel batch.

    The result is empty when no valid table exists.
    """

    return _load_table(kernel, device_name, tuple(shape.items()))


@functools.cache
def _resolve(
    kernel: TunableKernel,
    device_name: str,
    kernel_batch: int,
    shape_items: tuple[tuple[str, int | str], ...],
) -> KernelConfig:
    table = _load_table(kernel, device_name, shape_items)
    if not table:
        return MappingProxyType(kernel.default(dict(shape_items)))
    nearest = min(table, key=lambda batch: (abs(batch - kernel_batch), batch))
    return table[nearest]


def get_kernel_config(
    kernel: TunableKernel, device_name: str, kernel_batch: int, **shape: int | str
) -> KernelConfig:
    """Return the launch config for ``shape`` at ``kernel_batch`` on ``device_name``.

    Uses the entry for the nearest tuned kernel batch (the smaller on a tie),
    or ``kernel.default`` when there is no valid table. Results are cached, so
    this is cheap enough to call on every launch.
    """

    return _resolve(kernel, device_name, kernel_batch, tuple(shape.items()))


_DERIVED_CACHES: list[Callable[[], None]] = []


def config_cache(fn: Callable[..., _T]) -> Callable[..., _T]:
    """Memoize ``fn``, which derives values from tuned configs.

    A kernel can cache its resolved launch (config plus derived grid sizes) so
    a hot call is one dictionary lookup; the cache is cleared with the tables.
    """

    cached = functools.cache(fn)
    _DERIVED_CACHES.append(cached.cache_clear)
    return cached


def _clear_cache() -> None:
    """Forget loaded tables, for tests that change files or the environment."""

    _load_table.cache_clear()
    _resolve.cache_clear()
    for clear in _DERIVED_CACHES:
        clear()
