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


def _require_int(value: object, name: str, *, minimum: int) -> int:
    """Validate that ``value`` is a strict non-bool integer >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        if minimum == 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if minimum == 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    if value < minimum:
        if minimum == 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if minimum == 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def _as_strict_int(value: object) -> int | None:
    """Return ``value`` if it is a strict non-bool ``int``, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


@dataclass(frozen=True)
class CoreBudget:
    """Explicit Cube and Vector AI Core budget for a single execution lane."""

    cube_cores: int
    vector_cores: int

    def __post_init__(self) -> None:
        _require_int(self.cube_cores, "cube_cores", minimum=1)
        _require_int(self.vector_cores, "vector_cores", minimum=1)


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
    _require_int(device_cube_cores, "device_cube_cores", minimum=1)
    _require_int(device_vector_cores, "device_vector_cores", minimum=1)
    _require_int(reserved_cube, "reserved_cube", minimum=0)
    _require_int(reserved_vector, "reserved_vector", minimum=0)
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

    for idx, budget in enumerate(budgets):
        if not isinstance(budget, CoreBudget):
            raise TypeError(f"budgets[{idx}] must be a CoreBudget, got {type(budget).__name__}")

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
    cube: Any = None
    vector: Any = None
    if isinstance(raw_limit, Mapping):
        cube = _first_present(raw_limit, ("cube_core_num", "cube_num", "cube_cores"))
        vector = _first_present(raw_limit, ("vector_core_num", "vector_num", "vector_cores"))
    elif isinstance(raw_limit, (tuple, list)):
        if len(raw_limit) != 2:
            return None
        cube, vector = raw_limit[0], raw_limit[1]
    else:
        cube = _first_present_attr(raw_limit, ("cube_core_num", "cube_num", "cube_cores"))
        vector = _first_present_attr(raw_limit, ("vector_core_num", "vector_num", "vector_cores"))
    cube_int = _as_strict_int(cube)
    vector_int = _as_strict_int(vector)
    if cube_int is None or vector_int is None:
        return None
    return cube_int, vector_int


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
    if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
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
    current_device_fn = getattr(npu, "current_device", None)
    is_initialized_fn = getattr(npu, "is_initialized", None)
    previous_device: Any = None
    has_previous_device = False
    device_initialized = True
    if callable(is_initialized_fn):
        try:
            device_initialized = bool(is_initialized_fn())
        except Exception as exc:
            return CoreLimitCapability(
                supported=False,
                reason=f"failed to check NPU initialization state before probing {device_id}: {exc}",
            )

    if device_initialized and callable(set_device):
        if not callable(current_device_fn):
            return CoreLimitCapability(
                supported=False,
                reason=(
                    f"cannot preserve caller NPU device before probing {device_id}: "
                    "current_device() is unavailable"
                ),
            )
        try:
            previous_device = current_device_fn()
        except Exception as exc:
            return CoreLimitCapability(
                supported=False,
                reason=f"failed to query current NPU device before probing {device_id}: {exc}",
            )
        if previous_device is None:
            return CoreLimitCapability(
                supported=False,
                reason=(
                    f"cannot preserve caller NPU device before probing {device_id}: "
                    "current_device() returned None"
                ),
            )
        has_previous_device = True

    raw_limit: Any = None
    probe_error: str | None = None
    restore_error: str | None = None
    attempted_switch = False
    try:
        if callable(set_device):
            attempted_switch = True
            try:
                set_device(device_id)
            except Exception as exc:
                probe_error = f"failed to initialize NPU device {device_id}: {exc}"
        if probe_error is None:
            try:
                raw_limit = npu.get_device_limit(device_id)
            except Exception as exc:
                probe_error = f"get_device_limit({device_id}) failed: {exc}"
    finally:
        if (
            attempted_switch
            and callable(set_device)
            and has_previous_device
            and previous_device != device_id
        ):
            try:
                set_device(previous_device)
                if callable(current_device_fn):
                    restored_device = current_device_fn()
                    if restored_device != previous_device:
                        restore_error = (
                            f"failed to restore previous NPU device {previous_device!r} "
                            f"after probing device {device_id}: current device is "
                            f"{restored_device!r}"
                        )
            except Exception as exc:
                restore_error = (
                    f"failed to restore previous NPU device {previous_device!r} "
                    f"after probing device {device_id}: {exc}"
                )

    if restore_error is not None:
        reason = f"{probe_error}; {restore_error}" if probe_error is not None else restore_error
        return CoreLimitCapability(supported=False, reason=reason)
    if probe_error is not None:
        return CoreLimitCapability(supported=False, reason=probe_error)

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
        self._active = False

    def __enter__(self) -> NpuStreamCoreLimitScope:
        if self._active:
            raise RuntimeError(
                "NpuStreamCoreLimitScope is not re-entrant; use a separate scope instance"
            )
        npu, err = _resolve_npu_module(self._explicit_npu_module)
        if npu is None:
            raise RuntimeError(f"Cannot enter NpuStreamCoreLimitScope: {err}")

        set_stream_limit = getattr(npu, "set_stream_limit", None)
        if not callable(set_stream_limit):
            raise RuntimeError("Cannot enter NpuStreamCoreLimitScope: set_stream_limit is missing")

        prior_limit = self._read_prior_limit(npu)
        if prior_limit is None and not callable(getattr(npu, "reset_stream_limit", None)):
            raise RuntimeError(
                "Cannot enter NpuStreamCoreLimitScope: reset_stream_limit is required "
                "when no prior stream limit exists"
            )

        self._active = True
        self._npu = npu
        self._prior_limit = prior_limit
        try:
            set_stream_limit(
                self._stream,
                cube_num=self._budget.cube_cores,
                vector_num=self._budget.vector_cores,
            )
        except BaseException as enter_exc:
            try:
                self._restore_limit()
            except BaseException as restore_exc:
                enter_exc.add_note(
                    f"Additionally failed to roll back NPU stream core limit: {restore_exc}"
                )
            finally:
                self._active = False
                self._npu = None
                self._prior_limit = None
            raise

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        try:
            self._restore_limit()
        except BaseException as restore_exc:
            if exc_type is None:
                raise
            if exc_val is not None:
                exc_val.add_note(
                    f"Additionally failed to restore NPU stream core limit: {restore_exc}"
                )
        finally:
            self._active = False
            self._npu = None
            self._prior_limit = None
        return False

    def _read_prior_limit(self, npu: Any) -> tuple[int, int] | None:
        get_stream_limit = getattr(npu, "get_stream_limit", None)
        if not callable(get_stream_limit):
            raise RuntimeError("Cannot enter NpuStreamCoreLimitScope: get_stream_limit is missing")
        raw_prior = get_stream_limit(self._stream)
        if raw_prior is None:
            return None
        parsed = _parse_core_limit_values(raw_prior)
        if parsed is None:
            raise RuntimeError(
                f"Cannot enter NpuStreamCoreLimitScope: unrecognized prior stream limit {raw_prior!r}"
            )
        cube_cores, vector_cores = parsed
        if cube_cores == -1 and vector_cores == -1:
            return None
        if cube_cores <= 0 or vector_cores <= 0:
            raise RuntimeError(
                f"Cannot enter NpuStreamCoreLimitScope: invalid prior stream limit {raw_prior!r}"
            )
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

        raise RuntimeError(
            "Cannot restore NPU stream core limit: neither prior limit nor "
            "reset_stream_limit is available"
        )
