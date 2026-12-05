# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend NPU AI Core budget validation, probing, and stream-scoped limits.

This module is hardware-free at import time; ``torch`` and ``torch_npu`` are
resolved lazily inside runtime probe and stream-scope helpers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Literal


@dataclass(frozen=True)
class CoreBudget:
    """Explicit Cube and Vector AI Core budget for a single execution lane."""

    cube_cores: int
    vector_cores: int

    def __post_init__(self) -> None:
        if isinstance(self.cube_cores, bool) or self.cube_cores <= 0:
            raise ValueError(f"cube_cores must be a positive integer, got {self.cube_cores!r}")
        if isinstance(self.vector_cores, bool) or self.vector_cores <= 0:
            raise ValueError(f"vector_cores must be a positive integer, got {self.vector_cores!r}")


@dataclass(frozen=True)
class CoreLimitCapability:
    """Probed device capability for NPU stream-level AI Core limits."""

    supported: bool
    api_name: str | None = None
    device_cube_cores: int | None = None
    device_vector_cores: int | None = None
    reason: str | None = None


def validate_lane_budgets(
    budgets: Sequence[CoreBudget],
    device_cube_cores: int,
    device_vector_cores: int,
    *,
    reserved_cube: int = 0,
    reserved_vector: int = 0,
) -> None:
    """Validate that aggregate lane core budgets fit within device capacity."""
    if isinstance(device_cube_cores, bool) or device_cube_cores <= 0:
        raise ValueError(f"device_cube_cores must be a positive integer, got {device_cube_cores!r}")
    if isinstance(device_vector_cores, bool) or device_vector_cores <= 0:
        raise ValueError(
            f"device_vector_cores must be a positive integer, got {device_vector_cores!r}"
        )
    if isinstance(reserved_cube, bool) or reserved_cube < 0:
        raise ValueError(f"reserved_cube must be non-negative, got {reserved_cube!r}")
    if isinstance(reserved_vector, bool) or reserved_vector < 0:
        raise ValueError(f"reserved_vector must be non-negative, got {reserved_vector!r}")
    if reserved_cube >= device_cube_cores:
        raise ValueError(
            f"reserved_cube ({reserved_cube}) must be less than "
            f"device_cube_cores ({device_cube_cores})"
        )
    if reserved_vector >= device_vector_cores:
        raise ValueError(
            f"reserved_vector ({reserved_vector}) must be less than "
            f"device_vector_cores ({device_vector_cores})"
        )

    available_cube = device_cube_cores - reserved_cube
    available_vector = device_vector_cores - reserved_vector
    total_cube = sum(budget.cube_cores for budget in budgets)
    total_vector = sum(budget.vector_cores for budget in budgets)

    if total_cube > available_cube:
        raise ValueError(
            f"Aggregate cube core budget ({total_cube}) exceeds available device "
            f"cube cores ({available_cube}, device={device_cube_cores}, reserved={reserved_cube})"
        )
    if total_vector > available_vector:
        raise ValueError(
            f"Aggregate vector core budget ({total_vector}) exceeds available device "
            f"vector cores ({available_vector}, device={device_vector_cores}, "
            f"reserved={reserved_vector})"
        )


def _resolve_npu_module(npu_module: Any = None) -> tuple[Any, str | None]:
    """Lazily resolve ``torch.npu`` without importing hardware stacks at module import."""
    if npu_module is None:
        try:
            import torch
            import torch_npu  # noqa: F401
        except Exception as exc:
            return None, f"torch_npu is unavailable: {exc}"
        npu_module = getattr(torch, "npu", None)
        if npu_module is None:
            return None, "torch.npu namespace is missing"

    is_available = getattr(npu_module, "is_available", None)
    if callable(is_available):
        try:
            if not is_available():
                return None, "NPU runtime reports no available device"
        except Exception as exc:
            return None, f"NPU availability check failed: {exc}"

    return npu_module, None


def _parse_core_limit_values(raw_limit: Any) -> tuple[int, int] | None:
    """Parse ``get_device_limit`` / ``get_stream_limit`` dict or tuple responses."""
    if raw_limit is None:
        return None
    if isinstance(raw_limit, Mapping):
        cube = _first_present(raw_limit, ("cube_core_num", "cube_num", "cube_cores"))
        vector = _first_present(raw_limit, ("vector_core_num", "vector_num", "vector_cores"))
        if cube is None or vector is None:
            return None
        return int(cube), int(vector)
    if isinstance(raw_limit, (tuple, list)) and len(raw_limit) >= 2:
        return int(raw_limit[0]), int(raw_limit[1])
    cube = _first_present_attr(raw_limit, ("cube_core_num", "cube_num", "cube_cores"))
    vector = _first_present_attr(raw_limit, ("vector_core_num", "vector_num", "vector_cores"))
    if cube is not None and vector is not None:
        return int(cube), int(vector)
    return None


def _first_present(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _first_present_attr(obj: Any, attrs: tuple[str, ...]) -> Any:
    for attr in attrs:
        value = getattr(obj, attr, None)
        if value is not None:
            return value
    return None


def probe_core_limit_support(
    device_id: int = 0,
    *,
    npu_module: Any = None,
) -> CoreLimitCapability:
    """Probe whether Ascend NPU stream core-limit APIs are available and functional."""
    if isinstance(device_id, bool) or device_id < 0:
        return CoreLimitCapability(
            supported=False,
            reason=f"invalid NPU device_id: {device_id!r}",
        )

    npu, err = _resolve_npu_module(npu_module)
    if npu is None:
        return CoreLimitCapability(supported=False, reason=err)

    required_apis = (
        "get_device_limit",
        "set_stream_limit",
        "get_stream_limit",
        "reset_stream_limit",
    )
    missing = [name for name in required_apis if not callable(getattr(npu, name, None))]
    if missing:
        return CoreLimitCapability(
            supported=False,
            reason=f"missing required NPU core-limit API(s): {', '.join(missing)}",
        )

    set_device = getattr(npu, "set_device", None)
    if callable(set_device):
        try:
            set_device(device_id)
        except Exception as exc:
            return CoreLimitCapability(
                supported=False,
                reason=f"failed to initialize NPU device {device_id}: {exc}",
            )

    try:
        raw_limit = npu.get_device_limit(device_id)
    except Exception as exc:
        return CoreLimitCapability(
            supported=False,
            reason=f"get_device_limit({device_id}) failed: {exc}",
        )

    parsed = _parse_core_limit_values(raw_limit)
    if parsed is None:
        return CoreLimitCapability(
            supported=False,
            reason=f"unrecognized get_device_limit({device_id}) response: {raw_limit!r}",
        )

    cube_cores, vector_cores = parsed
    if cube_cores <= 0 or vector_cores <= 0:
        return CoreLimitCapability(
            supported=False,
            reason=(
                f"invalid device core limits from get_device_limit({device_id}): "
                f"cube={cube_cores}, vector={vector_cores}"
            ),
        )

    return CoreLimitCapability(
        supported=True,
        api_name="torch_npu.npu.set_stream_limit",
        device_cube_cores=cube_cores,
        device_vector_cores=vector_cores,
        reason=None,
    )


class NpuStreamCoreLimitScope:
    """Context manager applying and restoring stream-scoped AI Core limits."""

    def __init__(
        self,
        stream: Any,
        budget: CoreBudget,
        *,
        npu_module: Any = None,
    ) -> None:
        if not isinstance(budget, CoreBudget):
            raise TypeError(f"budget must be a CoreBudget, got {type(budget).__name__}")
        self._stream = stream
        self._budget = budget
        self._explicit_npu_module = npu_module
        self._npu: Any = None
        self._prior_limit: tuple[int, int] | None = None

    def __enter__(self) -> NpuStreamCoreLimitScope:
        npu, err = _resolve_npu_module(self._explicit_npu_module)
        if npu is None:
            raise RuntimeError(f"Cannot enter NpuStreamCoreLimitScope: {err}")

        set_stream_limit = getattr(npu, "set_stream_limit", None)
        if not callable(set_stream_limit):
            raise RuntimeError("Cannot enter NpuStreamCoreLimitScope: set_stream_limit is missing")

        self._npu = npu
        self._prior_limit = self._read_prior_limit(npu)

        set_stream_limit(
            self._stream,
            cube_num=self._budget.cube_cores,
            vector_num=self._budget.vector_cores,
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        try:
            self._restore_limit()
        except Exception:
            if exc_type is None:
                raise
        return False

    def _read_prior_limit(self, npu: Any) -> tuple[int, int] | None:
        get_stream_limit = getattr(npu, "get_stream_limit", None)
        if not callable(get_stream_limit):
            return None
        raw_prior = get_stream_limit(self._stream)
        parsed = _parse_core_limit_values(raw_prior)
        if parsed is None:
            return None
        cube_cores, vector_cores = parsed
        if cube_cores <= 0 or vector_cores <= 0:
            return None
        return cube_cores, vector_cores

    def _restore_limit(self) -> None:
        npu = self._npu
        if npu is None:
            return
        if self._prior_limit is not None:
            prior_cube, prior_vector = self._prior_limit
            npu.set_stream_limit(
                self._stream,
                cube_num=prior_cube,
                vector_num=prior_vector,
            )
            return

        reset_stream_limit = getattr(npu, "reset_stream_limit", None)
        if callable(reset_stream_limit):
            reset_stream_limit(self._stream)
            return

        npu.set_stream_limit(self._stream, cube_num=-1, vector_num=-1)
