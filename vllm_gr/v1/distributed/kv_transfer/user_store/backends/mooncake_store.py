# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Transfer ordered KV pages through registered Mooncake buffers."""

from __future__ import annotations

import json
import logging
import os
import socket
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import TIMEOUT_MAX, Condition, Lock, Thread
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any

import regex as re

from ..store import SnapshotPayloadError, SnapshotStoreError, UserStoreDrainError
from . import _validate_read_sizes

if TYPE_CHECKING:
    from ..worker import UserStoreTransfer

logger = logging.getLogger(f"vllm.{__name__}")
_DEFAULT_BUFFER_BYTES = 4 * 1024**3
_DEFAULT_KV_LEASE_TTL_MS = 10_000
_LEASE_RETRY_MARGIN_MS = 100
_MAX_LEASE_RETRIES = 2
_CLOSE_LEASE_WAIT_S = 1.0
# Mooncake's Python remove() returns the native status from include/types.h.
_OBJECT_NOT_FOUND = -704
_OBJECT_HAS_LEASE = -706
_CHECKSUM_MISMATCH = -801
# Only terminal metadata rejections and a verified checksum failure allow page reuse.
# A transfer error, timeout or unknown result cannot prove that DMA has stopped.
_REJECTED = {-10, -101, -200, -400, -600, -601, -702, -703}
_TERMINAL_ERRORS = _REJECTED | {_OBJECT_NOT_FOUND, _CHECKSUM_MISMATCH}


@dataclass(frozen=True)
class _DeferredDiscard:
    ready_at: float
    retries: int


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


class MooncakeSnapshotStore:
    """Write one immutable object per K/V tensor, gathering pages in logical order."""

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
        except Exception:
            try:
                client.close()
            except Exception:
                logger.exception("Failed to close Mooncake Store after setup failure")
            raise

        self._client = client
        self._transfer: UserStoreTransfer | None = None
        self._registered: dict[int, int] = {}
        self._uncertain = False
        # Readability is published only for complete writes. Cleanup can shrink
        # the ownership inventory without changing the original payload layout.
        self._readable_sizes: dict[str, tuple[int, ...]] = {}
        self._objects: dict[str, dict[str, int | str | None]] = {}
        self._closed = False
        self._lock = Lock()
        self._retry_condition = Condition(self._lock)
        self._retry_thread: Thread | None = None
        self._deferred: dict[tuple[str, str], _DeferredDiscard] = {}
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
            self._transfer = transfer
            try:
                end = 0
                for addr, size in regions:
                    if addr <= 0 or size <= 0 or addr < end:
                        raise SnapshotStoreError("Invalid or overlapping KV buffers")
                    status = self._client.register_buffer(addr, size)
                    if type(status) is not int or status != 0:
                        raise SnapshotStoreError("Mooncake buffer registration failed")
                    self._registered[addr] = end = addr + size
            except Exception:
                self._unregister()
                raise

    def _unregister(self) -> None:
        for addr in tuple(self._registered):
            try:
                status = self._client.unregister_buffer(addr)
            except Exception:
                logger.exception("Mooncake buffer unregistration failed")
                continue
            if type(status) is int and status == 0:
                del self._registered[addr]
        if self._registered:
            self._uncertain = True
            raise UserStoreDrainError("Mooncake buffer unregistration failed")
        self._transfer = None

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
            transfer.drain()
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
                if any(v < 0 and v not in _TERMINAL_ERRORS for v in result):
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
                empty = [k for k, v in zip(keys, result) if not v]
                found = self._client.batch_is_exist(empty)
                if len(found) == len(empty) and any(type(v) is int and v == 0 for v in found):
                    raise SnapshotPayloadError("missing", "Missing Mooncake object")
                raise SnapshotStoreError("Mooncake returned no data")
            elif any(v < 0 for v in result):
                raise SnapshotStoreError(f"Mooncake batch GET failed: {result}")

    def discard(self, generation: str) -> bool:
        with self._lock:
            self._require_open()
            return self._discard_locked(generation)

    def _discard_locked(self, generation: str) -> bool:
        self._readable_sizes.pop(generation, None)
        for key in tuple(self._objects.get(generation, ())):
            if (generation, key) not in self._deferred:
                self._remove_key(generation, key, retries=0)
        failures = {}
        for key, status in self._objects.get(generation, {}).items():
            retry = self._deferred.get((generation, key))
            if retry is None or retry.retries == _MAX_LEASE_RETRIES:
                failures[key] = status
        if failures:
            raise SnapshotStoreError(
                f"Mooncake discard failed for generation {generation}: {failures}"
            )
        return generation not in self._objects

    def _remove_key(self, generation: str, key: str, *, retries: int | None) -> None:
        identity = (generation, key)
        self._deferred.pop(identity, None)
        keys = self._objects[generation]
        try:
            status: int | str = self._client.remove(key, False)
        except Exception as error:
            status = f"{type(error).__name__}: {error}"
        if status in (0, _OBJECT_NOT_FOUND):
            del keys[key]
            if not keys:
                del self._objects[generation]
            return
        keys[key] = status
        # After a lease handoff, the scheduler will not retry a transient error.
        if status != _OBJECT_HAS_LEASE and not (
            retries is not None and 0 < retries < _MAX_LEASE_RETRIES
        ):
            return
        ready_at = monotonic() + self._lease_retry_ms / 1000
        exhausted = retries is None or retries == _MAX_LEASE_RETRIES
        if not exhausted and self._retry_thread is None:
            worker = Thread(target=self._retry_discards, name="mooncake-discard", daemon=True)
            try:
                worker.start()
            except RuntimeError as error:
                raise SnapshotStoreError(
                    f"Could not schedule Mooncake discard for {generation} key {key}"
                ) from error
            self._retry_thread = worker
        self._deferred[identity] = _DeferredDiscard(
            ready_at, _MAX_LEASE_RETRIES if retries is None else retries
        )
        if exhausted:
            return
        self._retry_condition.notify()
        logger.info(
            "[user-store-mooncake] discard deferred generation=%s key=%s status=%s retry_in_ms=%d",
            generation,
            key,
            status,
            self._lease_retry_ms,
        )

    def _retry_discards(self) -> None:
        while True:
            with self._retry_condition:
                # New deadlines append in monotonic order. Exhausted leases
                # keep their deadline for close but have no background retry.
                for (generation, key), retry in self._deferred.items():
                    if retry.retries < _MAX_LEASE_RETRIES:
                        break
                else:
                    self._retry_thread = None
                    return
                if self._closed:
                    self._retry_thread = None
                    return
                remaining = retry.ready_at - monotonic()
                if remaining > 0:
                    self._retry_condition.wait(timeout=remaining)
                    continue
                self._remove_key(generation, key, retries=retry.retries + 1)
                if generation not in self._objects:
                    logger.info("[user-store-mooncake] discard completed generation=%s", generation)
                elif key in self._objects[generation] and (
                    retry.retries + 1 == _MAX_LEASE_RETRIES
                    or (generation, key) not in self._deferred
                ):
                    logger.error(
                        "[user-store-mooncake] delayed discard failed "
                        "generation=%s key=%s status=%s",
                        generation,
                        key,
                        self._objects[generation][key],
                    )

    def _require_open(self) -> None:
        if self._uncertain:
            raise UserStoreDrainError("Mooncake pages quarantined")
        if self._closed:
            raise SnapshotStoreError("The Mooncake snapshot store is closed")

    def close(self) -> None:
        """Finish eligible deletes and report residual keys after SDK close.

        The shared deadline limits extra lease waiting. A synchronous SDK call
        that has already started can take longer.
        """
        with self._retry_condition:
            if self._closed:
                return
            self._closed = True
            self._readable_sizes.clear()
            worker = self._retry_thread
            self._retry_condition.notify()

        deadline = monotonic() + _CLOSE_LEASE_WAIT_S
        try:
            if worker is not None:
                worker.join()
            if self._uncertain:
                raise UserStoreDrainError("Mooncake pages quarantined")
            for generation, keys in tuple(self._objects.items()):
                for key in tuple(keys):
                    if (generation, key) not in self._deferred:
                        self._remove_key(generation, key, retries=None)
            lease_ms = self._lease_retry_ms - _LEASE_RETRY_MARGIN_MS
            for (generation, key), retry in self._deferred.copy().items():
                if retry.ready_at > deadline and lease_ms > 1000 * _CLOSE_LEASE_WAIT_S:
                    break
                remaining = min(retry.ready_at, deadline) - monotonic()
                if remaining > 0:
                    sleep(remaining)
                self._remove_key(generation, key, retries=None)
            self._unregister()
        finally:
            self._deferred.clear()
            try:
                status = self._client.close()
                if status not in (None, 0):
                    raise SnapshotStoreError(f"Mooncake Store close failed with status {status}")
            except Exception as error:
                if self._objects:
                    raise SnapshotStoreError(
                        f"Mooncake cleanup incomplete at close: {self._objects}. "
                        f"SDK close also failed: {error}"
                    ) from error
                raise
        if self._objects:
            raise SnapshotStoreError(f"Mooncake cleanup incomplete at close: {self._objects}")
