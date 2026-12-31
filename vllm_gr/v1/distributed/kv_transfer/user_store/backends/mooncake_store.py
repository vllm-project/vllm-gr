# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Transfer ordered KV pages through registered Mooncake buffers."""

from __future__ import annotations

import json
import logging
import os
import socket
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from hashlib import sha256
from heapq import heapify, heappop, heappush
from itertools import count
from pathlib import Path
from threading import TIMEOUT_MAX, Condition, Lock, Thread
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, NoReturn

import regex as re

from ..store import (
    CloseFailure,
    CloseOutcome,
    SnapshotCleanupError,
    SnapshotPayloadError,
    SnapshotStoreError,
    UserStoreDrainError,
)
from . import _validate_read_sizes

if TYPE_CHECKING:
    from ..worker import UserStoreTransfer

logger = logging.getLogger(f"vllm.{__name__}")
_DEFAULT_BUFFER_BYTES = 4 * 1024**3
_DEFAULT_KV_LEASE_TTL_MS = 10_000
_LEASE_RETRY_MARGIN_MS = 100
_MAX_DISCARD_RETRIES = 2
# Reserve room for rolling back an entire batch during a sustained outage.
_MAX_CLEANUP_KEYS = 1024
_RECOVERY_BATCH_SIZE = 8
_CLOSE_LEASE_WAIT_S = 1.0
# Mooncake's Python remove() returns the native status from include/types.h.
_INVALID_WRITE = -700
_OBJECT_NOT_FOUND = -704
_OBJECT_HAS_LEASE = -706
_LEASE_EXPIRED = -707
_CHECKSUM_MISMATCH = -801
_RPC_FAIL = -900
_RPC_TIMEOUT = -901
_TENANT_QUOTA_EXCEEDED = -1700
_TENANT_NOT_REGISTERED = -1701
# A transfer error, timeout or unknown result cannot prove that DMA has stopped.
_REJECTED = {-10, -101, -200, -400, -600, -601, -702, -703}
_TERMINAL_ERRORS = _REJECTED | {_OBJECT_NOT_FOUND, _CHECKSUM_MISMATCH}
# GET checks lease expiry before submission or after successful transfer.
_GET_TERMINAL_ERRORS = _TERMINAL_ERRORS | {_LEASE_EXPIRED}
# Batch PUT reports master RPC failures before submission or after waiting for transfers.
# Tenant admission failures occur before transferring that key.
_PUT_TERMINAL_ERRORS = _TERMINAL_ERRORS | {
    _INVALID_WRITE,
    _RPC_FAIL,
    _RPC_TIMEOUT,
    _TENANT_QUOTA_EXCEEDED,
    _TENANT_NOT_REGISTERED,
}


_Deadline = tuple[float, int, str, str]


@dataclass(frozen=True)
class _DeferredDiscard:
    ready_at: float
    retries: int
    leased: bool
    sequence: int


def _size(value: object, name: str) -> int:
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(gb|mb|kb|b)?\s*", value.lower())
        if match:
            units = {"gb": 1024**3, "mb": 1024**2, "kb": 1024, "b": 1}
            return int(float(match[1]) * units[match[2] or "b"])
    raise ValueError(f"Invalid Mooncake {name}")


def _setup_arguments(config_path: str | None) -> tuple[tuple[Any, ...], dict[str, str], int]:
    path = config_path if config_path is not None else os.environ.get("MOONCAKE_CONFIG_PATH")
    if not path:
        raise ValueError("Set config_path or MOONCAKE_CONFIG_PATH for mooncake_store")
    with Path(path).open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError("The Mooncake config must be a JSON object")

    metadata_server = config.get("metadata_server")
    master_server = config.get("master_server_address")
    if not all(
        isinstance(value, str) and value.strip() for value in (metadata_server, master_server)
    ):
        raise ValueError("Mooncake config requires metadata_server and master_server_address")

    mode = config.get("mode", "embedded")
    if mode not in ("embedded", "standalone-store"):
        raise ValueError(f"Unsupported Mooncake mode: {mode!r}")
    global_default = _DEFAULT_BUFFER_BYTES if mode == "embedded" else 0
    global_size = _size(config.get("global_segment_size", global_default), "global_segment_size")
    local_size = _size(config.get("local_buffer_size", _DEFAULT_BUFFER_BYTES), "local_buffer_size")
    if local_size <= 0 or (global_size > 0) != (mode == "embedded"):
        raise ValueError("Mooncake buffer sizes do not match the selected mode")
    lease_ttl_ms = config.get("kv_lease_ttl_ms", _DEFAULT_KV_LEASE_TTL_MS)
    if (
        type(lease_ttl_ms) is not int
        or not 0 < lease_ttl_ms <= int(TIMEOUT_MAX) * 1000 - _LEASE_RETRY_MARGIN_MS
    ):
        raise ValueError("Mooncake kv_lease_ttl_ms must be a positive supported integer")

    args = (
        config.get("local_hostname", socket.gethostname()),
        metadata_server,
        global_size,
        local_size,
        config.get("protocol", "rdma"),
        config.get("device_name", ""),
        master_server,
    )
    if config.get("device_name_per_gpu") is not None:
        raise ValueError("Ascend UserStoreConnector does not support device_name_per_gpu")
    tenant = config.get("tenant_id")
    if tenant is not None and not isinstance(tenant, str):
        raise TypeError("Mooncake tenant_id must be a string or null")
    tenant = (tenant or "").strip()
    kwargs = {"tenant_id": tenant} if tenant and tenant != "default" else {}
    return args, kwargs, lease_ttl_ms


def _object_key(generation: str, index: int) -> str:
    digest = sha256(generation.encode()).hexdigest()
    return f"vllm-gr:user-store:v1:{digest}:{index}"


def _memory_replica_lengths(replicas: list[Any]) -> list[int]:
    lengths = []
    for replica in replicas:
        if replica.is_memory_replica():
            lengths.append(replica.get_memory_descriptor().buffer_descriptor.size)
        elif not (replica.is_disk_replica() or replica.is_local_disk_replica()):
            # An unsupported tier may take precedence over MEMORY in the SDK.
            return []
    return lengths


class MooncakeSnapshotStore:
    """Write one immutable object per K/V tensor, gathering pages in logical order.

    A MEMORY-only deployment uses a Master with an empty root_fs_dir and
    enable_offload disabled, clients with enable_ssd_offload disabled, and
    no retained disk replicas. The SDK looks up replicas again at GET time,
    so preflight checks the current descriptors only.
    """

    def __init__(self, config_path: str | None = None) -> None:
        args, kwargs, lease_ttl_ms = _setup_arguments(config_path)
        try:
            from mooncake.store import MooncakeDistributedStore
        except ImportError as exc:
            raise RuntimeError(
                "Install mooncake-transfer-engine for the mooncake_store backend"
            ) from exc

        client = MooncakeDistributedStore()
        try:
            status = client.setup(*args, **kwargs)
            if status != 0:
                raise SnapshotStoreError(f"Mooncake Store setup failed with status {status}")
        except BaseException as setup_error:
            try:
                client.close()
            except BaseException as cleanup_error:
                setup_error.add_note(f"Mooncake SDK close also failed: {cleanup_error!r}")
            raise

        self._client = client
        self._transfer: UserStoreTransfer | None = None
        self._registered: dict[int, int] = {}
        self._uncertain = False
        # Readability is published only for complete writes. Cleanup can shrink
        # the ownership inventory without changing the original payload layout.
        self._readable_sizes: dict[str, tuple[int, ...]] = {}
        self._probe_positions: dict[tuple[str, bool], int] = {}
        self._objects: dict[str, dict[str, int | str | None]] = {}
        self._closing: object | None = None
        self._closed = False
        self._close_error: CloseFailure | None = None
        self._lock = Lock()
        self._retry_condition = Condition(self._lock)
        self._retry_thread: Thread | None = None
        self._deferred: dict[tuple[str, str], _DeferredDiscard] = {}
        self._deadlines: list[_Deadline] = []
        self._recovery: list[_Deadline] = []
        self._sequence = count()
        self._lease_retry_ms = lease_ttl_ms + _LEASE_RETRY_MARGIN_MS

    def register_transfer(self, transfer: UserStoreTransfer) -> None:
        """Keep the views alive until the last SDK access and unregister."""
        with self._lock:
            self._require_open()
            if self._transfer is not None:
                raise SnapshotStoreError("Mooncake KV buffers already registered")
            regions = sorted(transfer.device_regions())
            if not regions:
                raise SnapshotStoreError("No Mooncake KV buffers")
            end = 0
            for addr, size in regions:
                if addr <= 0 or size <= 0 or addr < end:
                    raise SnapshotStoreError("Invalid or overlapping KV buffers")
                end = addr + size
            try:
                self._transfer = transfer
                for addr, size in regions:
                    # A native error can also follow an unconfirmed transport rollback.
                    self._uncertain = True
                    self._registered[addr] = addr + size
                    status = self._client.register_buffer(addr, size)
                    if type(status) is not int or status != 0:
                        raise UserStoreDrainError(
                            f"Mooncake buffer registration unconfirmed: {status!r}"
                        )
                    self._uncertain = False
            except UserStoreDrainError:
                raise
            except BaseException as error:
                if self._uncertain:
                    raise UserStoreDrainError("Mooncake buffer registration unconfirmed") from error
                self._unregister()
                raise

    def _unregister(self) -> None:
        failure = UserStoreDrainError("Mooncake buffer unregistration failed")
        for addr in tuple(self._registered):
            try:
                status = self._client.unregister_buffer(addr)
            except BaseException as error:
                # An interrupted call has no confirmed result. Still try the
                # other drained regions, without retrying this address.
                failure.add_note(f"Unregister {addr}: {type(error).__name__}: {error}")
                continue
            if type(status) is int and status == 0:
                del self._registered[addr]
            else:
                failure.add_note(f"Unregister {addr} returned {status!r}")
        if self._registered:
            self._uncertain = True
            raise failure
        self._transfer = None

    def _check_unresolved(
        self, generation: str, keys: list[str], unresolved: list[int], *, empty_read: bool = False
    ) -> NoReturn:
        # Existence probes conflate an unavailable replica with an absent object.
        # Keep independent cursors so one failure path cannot starve another.
        cursor = (generation, empty_read)
        position = bisect_left(unresolved, self._probe_positions.get(cursor, 0))
        index = unresolved[position % len(unresolved)]
        self._probe_positions[cursor] = (index + 1) % len(keys)
        try:
            size = self._client.get_size(keys[index])
        except (OSError, RuntimeError) as error:
            raise SnapshotStoreError("Mooncake object lookup failed") from error
        if type(size) is int and size == _OBJECT_NOT_FOUND:
            raise SnapshotPayloadError("missing", "Missing Mooncake object")
        raise SnapshotStoreError(f"Mooncake read unresolved (size status: {size})")

    def _check_read_lengths(self, generation: str, keys: list[str], sizes: tuple[int, ...]) -> None:
        try:
            replicas = self._client.batch_get_replica_desc(keys)
        except (OSError, RuntimeError) as error:
            raise SnapshotStoreError("Mooncake metadata lookup failed") from error
        if not isinstance(replicas, dict):
            raise SnapshotStoreError("Invalid Mooncake metadata response")
        unresolved = []
        conflicting = False
        unsupported_tier = False
        # A definite mismatch anywhere in the snapshot takes precedence over
        # an inconclusive key. Scan the available descriptors before probing.
        for index, (key, expected) in enumerate(zip(keys, sizes, strict=True)):
            choices = replicas.get(key)
            if not choices:
                unresolved.append(index)
                continue
            lengths = _memory_replica_lengths(choices)
            if not lengths:
                unsupported_tier = True
                continue
            if all(type(n) is int and n > 0 and n != expected for n in lengths):
                raise SnapshotPayloadError("corrupt", "Mooncake replica length mismatch")
            if any(type(n) is not int or n != expected for n in lengths):
                # The SDK may select a shorter local replica and return TRANSFER_FAIL.
                conflicting = True
        if unresolved:
            self._check_unresolved(generation, keys, unresolved)
        if unsupported_tier:
            raise SnapshotStoreError("Mooncake restore requires selectable MEMORY replicas")
        if conflicting:
            raise SnapshotStoreError("Mooncake replica lengths are inconclusive")

    def transfer_pages(
        self, generation: str, blocks: tuple[int, ...], sizes: tuple[int, ...], *, write: bool
    ) -> None:
        with self._lock:
            self._require_open()
            transfer = self._transfer
            _validate_read_sizes(sizes)
            if transfer is None or not blocks:
                raise SnapshotStoreError("Missing registered KV pages")
            if write and generation in self._objects:
                raise SnapshotStoreError("Duplicate snapshot generation")
            if not write and self._readable_sizes.get(generation) != sizes:
                raise SnapshotStoreError("Generation is unavailable or sizes do not match")
            addresses = transfer.page_addresses(blocks)
            lengths = []
            bases = list(self._registered)
            for row, size in zip(addresses, sizes, strict=True):
                span, remainder = divmod(size, len(blocks))
                if remainder or len(row) != len(blocks) or size > 0x7FFFFFFF:
                    raise SnapshotStoreError("Invalid Mooncake buffer dimensions")
                for ptr in row:
                    i = bisect_right(bases, ptr) - 1
                    if i < 0 or ptr + span > self._registered[bases[i]]:
                        raise SnapshotStoreError("Unregistered Mooncake page")
                lengths.append([span] * len(row))
            keys = [_object_key(generation, i) for i in range(len(sizes))]
            if len(set(keys)) != len(keys) or (
                not write and keys != list(self._objects[generation])
            ):
                raise SnapshotStoreError("Inconsistent Mooncake object keys or order")
            if write:
                self._admit_write(len(keys))
            else:
                self._check_read_lengths(generation, keys, sizes)
            try:
                transfer.drain()
            except UserStoreDrainError:
                self._uncertain = True
                raise
            if write:
                # Batch submission can commit any subset, even on a lost reply.
                self._objects[generation] = dict.fromkeys(keys)
            self._uncertain = True
            try:
                result = (
                    self._client.batch_put_from_multi_buffers(keys, addresses, lengths)
                    if write
                    else self._client.batch_get_into_multi_buffers(keys, addresses, lengths)
                )
                if (
                    not isinstance(result, (list, tuple))
                    or len(result) != len(keys)
                    or any(type(v) is not int for v in result)
                ):
                    raise ValueError("Invalid Mooncake reply")
                terminal_errors = _PUT_TERMINAL_ERRORS if write else _GET_TERMINAL_ERRORS
                if any(v < 0 and v not in terminal_errors for v in result):
                    # On the 0.3.14.post1 MEMORY path a failed BatchQuery fills
                    # every slot with the same RPC error before DMA submission.
                    query_failed = (
                        not write
                        and result[0] in (_RPC_FAIL, _RPC_TIMEOUT)
                        and result.count(result[0]) == len(result)
                    )
                    if not query_failed:
                        raise RuntimeError(f"Unconfirmed Mooncake transfer: {result}")
            except Exception as error:
                raise UserStoreDrainError("Mooncake DMA completion unknown") from error
            finally:
                transfer.drain()
            self._uncertain = False
            if write:
                if any(result):
                    self._discard_locked(generation)
                    raise SnapshotStoreError(f"Mooncake batch PUT failed: {result}")
                self._readable_sizes[generation] = sizes
            elif _OBJECT_NOT_FOUND in result:
                raise SnapshotPayloadError("missing", "Missing Mooncake object")
            elif _CHECKSUM_MISMATCH in result or any(
                v > 0 and v != n for v, n in zip(result, sizes)
            ):
                raise SnapshotPayloadError("corrupt", "Mooncake length or checksum mismatch")
            elif 0 in result:
                unresolved = [index for index, size in enumerate(result) if size == 0]
                self._check_unresolved(generation, keys, unresolved, empty_read=True)
            elif any(v < 0 for v in result):
                raise SnapshotStoreError(f"Mooncake batch GET failed: {result}")

    def _schedule_discard(
        self, generation: str, key: str, ready_at: float, retries: int, leased: bool
    ) -> None:
        sequence = next(self._sequence)
        self._deferred[generation, key] = _DeferredDiscard(ready_at, retries, leased, sequence)
        heap = self._recovery if retries == _MAX_DISCARD_RETRIES else self._deadlines
        heappush(heap, (ready_at, sequence, generation, key))

    def _compact_deadlines(self) -> None:
        # Stale entries from explicit retries are cheap to skip, but must not
        # grow indefinitely when the same keys are repeatedly rescheduled.
        if len(self._deadlines) + len(self._recovery) <= 2 * len(self._deferred) + 64:
            return
        self._deadlines.clear()
        self._recovery.clear()
        for (generation, key), retry in self._deferred.items():
            heap = self._recovery if retry.retries == _MAX_DISCARD_RETRIES else self._deadlines
            heap.append((retry.ready_at, retry.sequence, generation, key))
        heapify(self._deadlines)
        heapify(self._recovery)

    def _next_deadline(self, heap: list[_Deadline]) -> _Deadline | None:
        while heap:
            _, sequence, generation, key = heap[0]
            pending = self._deferred.get((generation, key))
            if pending is not None and pending.sequence == sequence:
                return heap[0]
            heappop(heap)
        return None

    def _admit_write(self, key_count: int) -> None:
        # Recover exhausted keys on later PUTs even when admission is paused.
        now = monotonic()
        for _ in range(_RECOVERY_BATCH_SIZE):
            pending = self._next_deadline(self._recovery)
            if pending is None or pending[0] > now:
                break
            _, _, generation, key = heappop(self._recovery)
            self._remove_key(generation, key, retries=_MAX_DISCARD_RETRIES)
        # Allow a single full snapshot even for layouts larger than the normal budget.
        if len(self._deferred) + key_count > max(_MAX_CLEANUP_KEYS, key_count):
            raise SnapshotStoreError("Mooncake cleanup backlog is full")

    def discard(self, generation: str) -> bool:
        with self._lock:
            self._require_open()
            return self._discard_locked(generation)

    def _discard_locked(self, generation: str) -> bool:
        self._readable_sizes.pop(generation, None)
        self._probe_positions.pop((generation, False), None)
        self._probe_positions.pop((generation, True), None)
        scheduling_error = None
        for key in tuple(self._objects.get(generation, ())):
            # Both retry queues own their keys once a deadline has been set.
            if (generation, key) not in self._deferred:
                try:
                    self._remove_key(generation, key, retries=0)
                except SnapshotStoreError as error:
                    # Account for the remaining submitted keys even if the thread failed to start.
                    scheduling_error = error
        if scheduling_error is not None:
            raise scheduling_error
        return generation not in self._objects

    def _remove_key(self, generation: str, key: str, *, retries: int | None) -> None:
        identity = (generation, key)
        previous = self._deferred.pop(identity, None)
        if previous is not None:
            self._compact_deadlines()
        keys = self._objects[generation]
        try:
            status: int | str = self._client.remove(key, False)
        except Exception as error:
            status = f"{type(error).__name__}: {error}"
        if type(status) is int and status in (0, _OBJECT_NOT_FOUND):
            del keys[key]
            if not keys:
                del self._objects[generation]
            return
        keys[key] = status
        if retries is None:
            return

        leased = status == _OBJECT_HAS_LEASE or (previous is not None and previous.leased)
        delay_ms = self._lease_retry_ms if leased else 1000 * (2**retries)
        ready_at = monotonic() + delay_ms / 1000
        if retries == _MAX_DISCARD_RETRIES:
            self._schedule_discard(generation, key, ready_at, retries, leased)
            return
        if self._retry_thread is None:
            worker = Thread(target=self._retry_discards, name="mooncake-discard", daemon=True)
            try:
                worker.start()
            except RuntimeError as error:
                # Keep the key eligible for admission-time recovery.
                self._schedule_discard(generation, key, ready_at, _MAX_DISCARD_RETRIES, leased)
                raise SnapshotStoreError(
                    f"Could not schedule Mooncake discard for {generation} key {key}"
                ) from error
            self._retry_thread = worker
        self._schedule_discard(generation, key, ready_at, retries, leased)
        self._retry_condition.notify()
        logger.info(
            "[user-store-mooncake] discard deferred generation=%s key=%s status=%s retry_in_ms=%d",
            generation,
            key,
            status,
            delay_ms,
        )

    def _retry_discards(self) -> None:
        while True:
            with self._retry_condition:
                pending = self._next_deadline(self._deadlines)
                if self._closing or pending is None:
                    self._retry_thread = None
                    self._retry_condition.notify_all()
                    return
                remaining = pending[0] - monotonic()
                if remaining > 0:
                    self._retry_condition.wait(timeout=remaining)
                    continue
                _, _, generation, key = heappop(self._deadlines)
                retry = self._deferred[generation, key]
                self._remove_key(generation, key, retries=retry.retries + 1)
                if generation not in self._objects:
                    logger.info("[user-store-mooncake] discard completed generation=%s", generation)
                elif key in self._objects[generation] and retry.retries + 1 == _MAX_DISCARD_RETRIES:
                    logger.error(
                        "[user-store-mooncake] delayed discard failed "
                        "generation=%s key=%s status=%s",
                        generation,
                        key,
                        self._objects[generation][key],
                    )

    def quarantine(self, outcome: CloseOutcome) -> None:
        """Retain device ownership after an unconfirmed adapter fence."""

        def mark_uncertain() -> None:
            self._uncertain = True

        outcome.coordinate(self._retry_condition, mark_uncertain)

    def _require_open(self) -> None:
        if self._uncertain:
            raise UserStoreDrainError("Mooncake pages quarantined")
        if self._closing:
            raise SnapshotStoreError("The Mooncake snapshot store is closed")

    def _cleanup_summary(self) -> str:
        # Bound shutdown diagnostics even if a large store is offline.
        generation, keys = next(iter(self._objects.items()))
        key, status = next(iter(keys.items()))
        count = sum(map(len, self._objects.values()))
        return (
            f"Mooncake cleanup incomplete at close: {len(self._objects)} generations, "
            f"{count} keys remaining; example generation={generation} key={key} status={status}"
        )

    @property
    def closed(self) -> bool:
        """Whether the close owner has published the final outcome."""
        return self._closed

    def close(self) -> None:
        """Finish eligible deletes and report residual keys after SDK close.

        The shared deadline limits extra lease waiting. A synchronous SDK call
        that has already started can take longer. SnapshotCleanupError means
        only remote objects remain. Device drain errors always take precedence.
        """
        outcome = CloseOutcome()
        owner = object()
        worker = None

        def claim() -> None:
            # A signal may interrupt either acquisition or notification.
            nonlocal worker
            if self._closing is None:
                worker = self._retry_thread
                self._closing = owner
            if self._closing is not owner:
                self._retry_condition.wait_for(lambda: self._closed)
                return
            self._readable_sizes.clear()
            self._probe_positions.clear()
            self._retry_condition.notify_all()

        def publish() -> None:
            # Waiters recheck the predicate only after this lock is released.
            self._retry_condition.notify_all()
            self._close_error = outcome.failure()
            self._closed = True

        outcome.coordinate(self._retry_condition, claim)
        if self._closing is not owner:
            if self._close_error is not None:
                self._close_error.reraise()
            if outcome.error is not None:
                raise outcome.error
            return
        try:
            self._finish_close(worker, outcome)
        except BaseException as error:
            outcome.record(error)
        finally:
            outcome.coordinate(self._retry_condition, publish)
        if outcome.error is not None:
            raise outcome.error

    def _join_retry_thread(self, worker: Thread) -> KeyboardInterrupt | SystemExit | None:
        try:
            worker.join()
        except (KeyboardInterrupt, SystemExit) as interrupt:
            # An interrupted join can mark a live thread stopped on Python 3.11/3.12.
            # Wait for the retry loop itself to relinquish the Store.
            try:
                with self._retry_condition:
                    stopped = self._retry_condition.wait_for(
                        lambda: self._retry_thread is None, timeout=_CLOSE_LEASE_WAIT_S
                    )
            except (KeyboardInterrupt, SystemExit):
                stopped = False
            if not stopped:
                self._uncertain = True
                raise UserStoreDrainError("Mooncake retry thread exit unconfirmed") from interrupt
            return interrupt
        return None

    def _finish_close(self, worker: Thread | None, outcome: CloseOutcome) -> None:
        # The retry thread needs the condition lock to exit before it can be joined.
        try:
            deadline = monotonic() + _CLOSE_LEASE_WAIT_S
            interrupt = self._join_retry_thread(worker) if worker is not None else None
            if interrupt is not None:
                outcome.record(interrupt)
            if self._uncertain:
                raise UserStoreDrainError("Mooncake pages quarantined")
            try:
                leased = []
                for generation, keys in tuple(self._objects.items()):
                    for key in tuple(keys):
                        if keys[key] != _OBJECT_HAS_LEASE:
                            self._remove_key(generation, key, retries=None)
                        if keys.get(key) == _OBJECT_HAS_LEASE:
                            leased.append((generation, key))
                if leased:
                    # Remaining lease time is unknown. Give every leased key a
                    # final attempt after a single shared wait, including new leases.
                    remaining = deadline - monotonic()
                    if remaining > 0:
                        sleep(remaining)
                    for generation, key in leased:
                        self._remove_key(generation, key, retries=None)
            except BaseException as error:
                outcome.record(error)
            finally:
                # Remote cleanup can be interrupted after local DMA has drained.
                self._unregister()
        except BaseException as error:
            outcome.record(error)
        finally:
            if self._registered and not isinstance(outcome.error, UserStoreDrainError):
                self._uncertain = True
                outcome.record(UserStoreDrainError("Mooncake buffer teardown unconfirmed"))
            self._deferred.clear()
            self._deadlines.clear()
            self._recovery.clear()
            try:
                self._close_client()
            except BaseException as error:
                outcome.record(error, "Mooncake SDK close")
        if self._objects and outcome.error is None:
            raise SnapshotCleanupError(self._cleanup_summary())

    def _close_client(self) -> None:
        try:
            status = self._client.close()
            if status is not None and (type(status) is not int or status != 0):
                raise SnapshotStoreError(f"Mooncake Store close failed with status {status}")
        except Exception as error:
            if self._objects:
                raise SnapshotStoreError(
                    f"{self._cleanup_summary()}. SDK close also failed: {error}"
                ) from error
            if isinstance(error, SnapshotStoreError):
                raise
            raise SnapshotStoreError(
                f"Mooncake SDK close failed: {type(error).__name__}: {error}"
            ) from error
