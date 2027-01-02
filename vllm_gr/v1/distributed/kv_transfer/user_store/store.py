# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Payload storage boundary and scheduler-owned snapshot publication."""

from __future__ import annotations

from collections.abc import Callable, Collection
from contextlib import AbstractContextManager
from dataclasses import dataclass
from threading import Condition
from typing import NoReturn, Protocol

from .protocol import (
    SnapshotKey,
    SnapshotLoadFailure,
    SnapshotManifest,
    SnapshotVersionKey,
    is_valid_manifest,
)


class UserStoreDrainError(RuntimeError):
    """The allocator must not reuse pages whose transfer may still be in flight."""


class SnapshotStoreError(RuntimeError):
    """The store could not complete a snapshot operation."""


class SnapshotCleanupError(SnapshotStoreError):
    """Remote keys remain after safe device teardown and successful SDK close."""


@dataclass(frozen=True, slots=True)
class CloseFailure:
    """Record an outcome for later close callers without retaining device-owning frames."""

    error_type: type[UserStoreDrainError] | type[SnapshotStoreError]
    message: str
    notes: tuple[str, ...]

    @classmethod
    def from_exception(cls, error: BaseException) -> CloseFailure:
        error_type: type[UserStoreDrainError] | type[SnapshotStoreError]
        message = str(error)
        if isinstance(error, UserStoreDrainError):
            error_type = UserStoreDrainError
        elif isinstance(error, SnapshotCleanupError):
            error_type = SnapshotCleanupError
        else:
            error_type = SnapshotStoreError
            if not isinstance(error, SnapshotStoreError):
                message = f"{type(error).__name__}: {message}"
        return cls(error_type, message, tuple(getattr(error, "__notes__", ())))

    def reraise(self) -> NoReturn:
        error = self.error_type(self.message)
        for note in self.notes:
            error.add_note(note)
        raise error


class CloseOutcome:
    """Preserve the primary error on the stack without retaining device-owning frames."""

    def __init__(self) -> None:
        self.error: BaseException | None = None

    def record(self, error: BaseException, stage: str = "Shutdown") -> None:
        if self.error is None:
            self.error = error
            return
        if not isinstance(self.error, UserStoreDrainError) and (
            isinstance(error, UserStoreDrainError)
            or isinstance(error, (KeyboardInterrupt, SystemExit))
            and isinstance(self.error, SnapshotStoreError)
        ):
            self.error, error = error, self.error
            stage = "Earlier shutdown step"
        self.error.add_note(f"{stage} also failed: {type(error).__name__}: {error}")

    def coordinate(self, condition: Condition, update: Callable[[], None]) -> None:
        """Retry only idempotent coordination, never an SDK operation."""
        while True:
            try:
                with condition:
                    update()
                return
            except (KeyboardInterrupt, SystemExit) as interrupt:
                self.record(interrupt)

    def failure(self) -> CloseFailure | None:
        return CloseFailure.from_exception(self.error) if self.error is not None else None


class SnapshotPayloadError(SnapshotStoreError):
    """This generation's requested payload is confirmed missing or corrupt."""

    def __init__(self, reason: SnapshotLoadFailure, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class SnapshotStore(Protocol):
    """Reserve and store the host payloads of a generation in manifest order."""

    def reserve(
        self, generation: str, sizes: tuple[int, ...]
    ) -> AbstractContextManager[Callable[[tuple[bytes, ...]], None]]:
        """Reserve before copying and release uncommitted capacity on exit."""
        ...

    def batch_get(self, generation: str, sizes: tuple[int, ...]) -> tuple[bytes, ...]: ...

    def discard(self, generation: str) -> bool:
        """Return True when removed or False after accepting deferred cleanup."""
        ...

    def close(self) -> None: ...


class SnapshotCatalog:
    """Track published generations and reject stale writes in EngineCore."""

    def __init__(self, max_history_bindings: int = 65_536) -> None:
        if type(max_history_bindings) is not int or max_history_bindings <= 0:
            raise ValueError("max_history_bindings must be a positive integer")
        self._max_history_bindings = max_history_bindings
        self._manifests: dict[SnapshotVersionKey, SnapshotManifest] = {}
        self._histories: dict[SnapshotVersionKey, SnapshotKey] = {}
        self._epochs: dict[SnapshotVersionKey, int] = {}
        self._epoch_floor = 0

    def lookup(self, key: SnapshotKey) -> SnapshotManifest | None:
        manifest = self._manifests.get(key.version_key)
        return manifest if manifest is not None and manifest.key == key else None

    def matches_history(self, key: SnapshotKey) -> bool:
        return self._histories.get(key.version_key, key) == key

    def can_admit_history(
        self, key: SnapshotKey, pending_versions: Collection[SnapshotVersionKey] = ()
    ) -> bool:
        version = key.version_key
        if version in self._histories or version in pending_versions:
            return self.matches_history(key)
        reserved = sum(item not in self._histories for item in set(pending_versions))
        return len(self._histories) + reserved < self._max_history_bindings

    def epoch(self, key: SnapshotVersionKey) -> int:
        return self._epochs.get(key, self._epoch_floor)

    def pin_epoch(self, key: SnapshotVersionKey) -> int:
        return self._epochs.setdefault(key, self._epoch_floor)

    def reclaim_unpublished(self, key: SnapshotVersionKey, *, dispatched: bool) -> None:
        if key in self._histories or key in self._manifests:
            return
        epoch = self._epochs.pop(key, None)
        if epoch is not None and (dispatched or epoch > self._epoch_floor):
            self._epoch_floor = max(self._epoch_floor, epoch + 1)

    def commit(self, manifest: SnapshotManifest, expected_epoch: int) -> bool:
        if not is_valid_manifest(manifest) or not self.can_admit_history(manifest.key):
            return False
        key = manifest.key.version_key
        if key in self._manifests or self.epoch(key) != expected_epoch:
            return False
        self._histories[key] = manifest.key
        self._manifests[key] = manifest
        self._epochs[key] = expected_epoch + 1
        return True

    def invalidate(
        self, key: SnapshotVersionKey, *, fence_pending_save: bool = False
    ) -> SnapshotManifest | None:
        manifest = self._manifests.pop(key, None)
        if manifest is not None or fence_pending_save:
            self._epochs[key] = self.epoch(key) + 1
        return manifest

    def invalidate_generation(self, key: SnapshotKey, generation: str) -> SnapshotManifest | None:
        manifest = self.lookup(key)
        if manifest is not None and manifest.generation == generation:
            return self.invalidate(key.version_key)
        return None

    def clear(self) -> tuple[str, ...]:
        """Revoke the published generations and return their payload handles."""
        generations = tuple(manifest.generation for manifest in self._manifests.values())
        self._manifests.clear()
        # A reset reclaims per-version fences without reusing a prior epoch.
        self._epoch_floor = max(self._epoch_floor, max(self._epochs.values(), default=0)) + 1
        self._epochs.clear()
        return generations
