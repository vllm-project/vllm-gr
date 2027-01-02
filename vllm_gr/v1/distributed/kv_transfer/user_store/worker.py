# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Execute one page-aligned user-history transfer outside model replay."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from threading import Condition, Lock
from typing import TYPE_CHECKING, Protocol

from .backends.mooncake_store import MooncakeSnapshotStore
from .protocol import (
    SnapshotManifest,
    SnapshotReceipt,
    is_valid_manifest,
    is_valid_payload_sizes,
)
from .store import (
    CloseFailure,
    CloseOutcome,
    SnapshotCleanupError,
    SnapshotPayloadError,
    SnapshotStoreError,
)
from .store import UserStoreDrainError as UserStoreDrainError

if TYPE_CHECKING:
    from .protocol import SnapshotLoadPlan, SnapshotSavePlan
    from .store import SnapshotStore


logger = logging.getLogger(f"vllm.{__name__}")


class UserStoreTransfer(Protocol):
    """The platform owns the KV page layout and the device access fence."""

    @property
    def layout_id(self) -> str: ...

    def register_kv_caches(self, kv_caches: Mapping[str, object]) -> None: ...

    def payload_sizes(self, block_ids: tuple[int, ...], block_size: int) -> tuple[int, ...]: ...

    def device_regions(self) -> set[tuple[int, int]]: ...

    def page_addresses(self, block_ids: tuple[int, ...]) -> list[list[int]]: ...

    def drain(self) -> None: ...

    def copy_to_host(self, block_ids: tuple[int, ...]) -> tuple[bytes, ...]:
        """Drain even on partial failure. Raise UserStoreDrainError if completion is unknown."""
        ...

    def copy_from_host(self, block_ids: tuple[int, ...], payloads: tuple[bytes, ...]) -> None:
        """Drain even on partial failure. Raise UserStoreDrainError if completion is unknown."""
        ...


def _payload_digests(payloads: tuple[bytes, ...]) -> tuple[str, ...]:
    return tuple(sha256(payload).hexdigest() for payload in payloads)


class UserStoreWorker:
    """Use registered pages for Mooncake and bounded byte payloads for local storage."""

    def __init__(
        self,
        store: SnapshotStore | MooncakeSnapshotStore,
        transfer: UserStoreTransfer,
        *,
        max_snapshot_bytes: int = 256 << 20,
    ) -> None:
        if type(max_snapshot_bytes) is not int or max_snapshot_bytes <= 0:
            raise ValueError("max_snapshot_bytes must be a positive integer")
        self.store = store
        self.transfer = transfer
        self.max_snapshot_bytes = max_snapshot_bytes
        self._idle = Condition()
        self._device_lock = Lock()
        self._active: set[object] = set()
        self._closing = False
        self._teardown_started: object | None = None
        self._closed = False
        self._close_error: CloseFailure | None = None
        self._unsafe = False
        self.successful_restores = 0
        self.restored_bytes = 0

    @contextmanager
    def _operation(self) -> Iterator[None]:
        operation = object()
        primary: BaseException | None = None
        try:
            with self._idle:
                if self._closing:
                    raise SnapshotStoreError("The user store worker is closed")
                if self._unsafe:
                    raise UserStoreDrainError("User Store pages quarantined")
                self._active.add(operation)
            yield
        except BaseException as error:
            primary = error
            raise
        finally:
            try:
                with self._idle:
                    self._complete_operation(operation)
            except (KeyboardInterrupt, SystemExit) as interrupt:
                outcome = CloseOutcome()
                outcome.record(interrupt)
                if primary is not None:
                    outcome.record(primary, "Operation")
                outcome.coordinate(self._idle, lambda: self._complete_operation(operation))
                if outcome.error is not None and outcome.error is not primary:
                    raise outcome.error

    def _complete_operation(self, operation: object) -> None:
        # Retry the notification even if the first attempt already removed this operation.
        self._active.discard(operation)
        if not self._active:
            self._idle.notify_all()

    @contextmanager
    def _device_access(self) -> Iterator[None]:
        # Recheck after CPU preparation and latch a failed fence before the next transfer.
        with self._device_lock:
            with self._idle:
                if self._unsafe:
                    raise UserStoreDrainError("User Store pages quarantined")
            try:
                yield
            except UserStoreDrainError as error:
                outcome = CloseOutcome()
                outcome.record(error)

                def quarantine_worker() -> None:
                    self._unsafe = True

                outcome.coordinate(self._idle, quarantine_worker)
                if isinstance(self.store, MooncakeSnapshotStore):
                    self.store.quarantine(outcome)
                raise

    def register_kv_caches(self, kv_caches: Mapping[str, object]) -> None:
        with self._operation(), self._device_access():
            self.transfer.register_kv_caches(kv_caches)
            if isinstance(self.store, MooncakeSnapshotStore):
                self.store.register_transfer(self.transfer)

    def _expected_sizes(
        self,
        block_ids: tuple[int, ...],
        block_size: int,
        num_tokens: int,
        history_length: int,
    ) -> tuple[int, ...]:
        if not 0 < num_tokens == len(block_ids) * block_size <= history_length:
            raise SnapshotStoreError(
                "Snapshot plan must cover whole pages within the verified history"
            )
        try:
            sizes = self.transfer.payload_sizes(block_ids, block_size)
        except ValueError as error:
            raise SnapshotStoreError("Invalid snapshot page plan") from error
        if not is_valid_payload_sizes(sizes):
            raise SnapshotStoreError("A snapshot must cover at least one nonempty KV payload")
        if sum(sizes) > self.max_snapshot_bytes:
            raise SnapshotStoreError("Snapshot exceeds max_snapshot_bytes")
        return sizes

    def restore_snapshot(self, plan: SnapshotLoadPlan) -> SnapshotReceipt:
        manifest = plan.manifest
        try:
            with self._operation():
                if not is_valid_manifest(manifest):
                    raise SnapshotStoreError("Snapshot manifest is malformed")
                sizes = self._expected_sizes(
                    plan.block_ids,
                    manifest.block_size,
                    manifest.num_tokens,
                    manifest.key.history_length,
                )
                direct = isinstance(self.store, MooncakeSnapshotStore)
                if (
                    manifest.layout_id != self.transfer.layout_id
                    or manifest.sizes != sizes
                    or direct != (manifest.store_backend == "mooncake_store")
                ):
                    raise SnapshotStoreError("Incompatible snapshot backend or KV layout")
                if isinstance(self.store, MooncakeSnapshotStore):
                    with self._device_access():
                        self.store.transfer_pages(
                            manifest.generation, plan.block_ids, sizes, write=False
                        )
                else:
                    parts = self.store.batch_get(manifest.generation, sizes)
                    if not isinstance(parts, tuple) or not all(isinstance(p, bytes) for p in parts):
                        raise SnapshotStoreError("Invalid snapshot payloads")
                    if (
                        tuple(map(len, parts)) != sizes
                        or _payload_digests(parts) != manifest.digests
                    ):
                        raise SnapshotPayloadError("corrupt", "Local payload verification failed")
                    with self._device_access():
                        self.transfer.copy_from_host(plan.block_ids, parts)
                # Count one completed worker receipt, independent of SDK metadata lookups.
                with self._idle:
                    self.successful_restores += 1
                    self.restored_bytes += sum(sizes)
        except (SnapshotStoreError, TimeoutError) as error:
            return SnapshotReceipt(
                plan.request_id,
                plan.operation_id,
                manifest.generation,
                "load",
                plan.block_ids,
                False,
                error=str(error).strip() or type(error).__name__,
                load_failure=error.reason if isinstance(error, SnapshotPayloadError) else None,
            )
        return SnapshotReceipt(
            plan.request_id, plan.operation_id, manifest.generation, "load", plan.block_ids, True
        )

    def stage_snapshot(self, plan: SnapshotSavePlan) -> SnapshotReceipt:
        try:
            with self._operation():
                sizes = self._expected_sizes(
                    plan.block_ids, plan.block_size, plan.num_tokens, plan.key.history_length
                )
                direct = isinstance(self.store, MooncakeSnapshotStore)
                reservation = (
                    nullcontext()
                    if isinstance(self.store, MooncakeSnapshotStore)
                    else self.store.reserve(plan.generation, sizes)
                )
                with reservation as commit, self._device_access():
                    parts = () if direct else self.transfer.copy_to_host(plan.block_ids)
                    if not direct and tuple(map(len, parts)) != sizes:
                        raise SnapshotStoreError(
                            "Snapshot payload sizes do not match the transfer plan"
                        )
                    digests = None if direct else _payload_digests(parts)
                    manifest = SnapshotManifest(
                        key=plan.key,
                        generation=plan.generation,
                        num_tokens=plan.num_tokens,
                        block_size=plan.block_size,
                        layout_id=self.transfer.layout_id,
                        sizes=sizes,
                        digests=digests,
                        store_backend="mooncake_store" if direct else "local_host",
                    )
                    if not is_valid_manifest(manifest):
                        raise SnapshotStoreError("Snapshot manifest is malformed")
                    if isinstance(self.store, MooncakeSnapshotStore):
                        self.store.transfer_pages(
                            plan.generation, plan.block_ids, sizes, write=True
                        )
                    else:
                        assert commit is not None
                        commit(parts)
        except (SnapshotStoreError, TimeoutError) as error:
            return SnapshotReceipt(
                plan.request_id,
                plan.operation_id,
                plan.generation,
                "save",
                plan.block_ids,
                False,
                error=str(error).strip() or type(error).__name__,
            )
        return SnapshotReceipt(
            plan.request_id,
            plan.operation_id,
            plan.generation,
            "save",
            plan.block_ids,
            True,
            manifest=manifest,
        )

    def discard(self, generation: str) -> bool:
        with self._operation():
            return self.store.discard(generation)

    def close(self) -> None:
        """Stop admission and wait through the last device fence before closing once."""
        outcome = CloseOutcome()
        owner = object()

        def claim() -> None:
            self._closing = True
            self._idle.notify_all()
            self._idle.wait_for(
                lambda: self._closed
                or (not self._active and self._teardown_started in (None, owner))
            )
            if not self._closed:
                self._teardown_started = owner

        def publish() -> None:
            self._idle.notify_all()
            if isinstance(self.store, MooncakeSnapshotStore) and not self.store.closed:
                # Admission stays closed. A caller interrupted before the
                # Store took ownership must not prevent the next caller trying.
                self._teardown_started = None
            else:
                self._close_error = outcome.failure()
                self._closed = True

        if isinstance(self.store, MooncakeSnapshotStore):
            # The connector drops its worker reference before calling close.
            # Defer an interrupt while waiting for the last device operation.
            outcome.coordinate(self._idle, claim)
        else:
            with self._idle:
                claim()
        if self._teardown_started is not owner:
            if self._close_error is not None:
                self._close_error.reraise()
            if outcome.error is not None:
                raise outcome.error
            return
        try:
            self.store.close()
        except SnapshotCleanupError as error:
            logger.warning("User Store closed with remote leftovers: %s", str(error))
        except BaseException as error:
            outcome.record(error)
        finally:
            if self._unsafe and not isinstance(outcome.error, UserStoreDrainError):
                outcome.record(UserStoreDrainError("User Store pages quarantined"))
            outcome.coordinate(self._idle, publish)
        if outcome.error is not None:
            raise outcome.error
