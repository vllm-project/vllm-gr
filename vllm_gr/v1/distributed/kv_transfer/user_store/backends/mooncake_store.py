# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Store snapshot bytes in Mooncake with independent catalog publication."""

from __future__ import annotations

import json
import logging
import os
import socket
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import TIMEOUT_MAX, Condition, Lock, Thread
from time import monotonic, sleep
from typing import Any

import regex as re

from ..store import SnapshotPayloadError, SnapshotStoreError
from . import _validate_read_sizes

logger = logging.getLogger(f"vllm.{__name__}")
_DEFAULT_BUFFER_BYTES = 4 * 1024**3
_DEFAULT_KV_LEASE_TTL_MS = 10_000
_LEASE_RETRY_MARGIN_MS = 100
_MAX_LEASE_RETRIES = 2
_CLOSE_LEASE_WAIT_S = 1.0
# Mooncake's Python remove() returns the native status from include/types.h.
_OBJECT_NOT_FOUND = -704
_OBJECT_HAS_LEASE = -706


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
    tenant = config.get("tenant_id", "default")
    kwargs = {"tenant_id": tenant} if tenant and tenant != "default" else {}
    return args, kwargs, lease_ttl_ms


def _object_key(generation: str, index: int) -> str:
    digest = sha256(generation.encode()).hexdigest()
    return f"vllm-gr:user-store:v1:{digest}:{index}"


class MooncakeSnapshotStore:
    """Store a generation as individually validated objects via host staging."""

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

    def batch_put(self, generation: str, payloads: tuple[bytes, ...]) -> None:
        with self._lock:
            self._require_open()
            if not payloads or any(not isinstance(part, bytes) or not part for part in payloads):
                raise SnapshotStoreError("A snapshot must contain nonempty byte payloads")
            if generation in self._objects:
                raise SnapshotStoreError("The snapshot generation is already stored")
            keys = tuple(_object_key(generation, index) for index in range(len(payloads)))
            sizes = tuple(map(len, payloads))
            attempted = 0
            try:
                for index, (key, payload) in enumerate(zip(keys, payloads, strict=True)):
                    # The current put may have committed even if its reply fails.
                    attempted = index + 1
                    status = self._client.put(key, payload)
                    if status != 0:
                        raise SnapshotStoreError(
                            f"Mooncake put failed for snapshot object {index}: {status}"
                        )
            except Exception:
                self._objects[generation] = dict.fromkeys(keys[:attempted])
                try:
                    self._discard_locked(generation)
                except SnapshotStoreError:
                    logger.exception("Mooncake could not discard a failed snapshot generation")
                raise
            self._objects[generation] = dict.fromkeys(keys)
            self._readable_sizes[generation] = sizes

    def batch_get(self, generation: str, sizes: tuple[int, ...]) -> tuple[bytes, ...]:
        payloads = []
        with self._lock:
            self._require_open()
            _validate_read_sizes(sizes)
            stored_sizes = self._readable_sizes.get(generation)
            if stored_sizes is None:
                raise SnapshotStoreError("The Mooncake generation is not readable in this store")
            if stored_sizes != sizes:
                raise SnapshotStoreError(
                    "The Mooncake snapshot payload sizes do not match the request"
                )
            for index, (key, size) in enumerate(zip(self._objects[generation], sizes, strict=True)):
                payload = self._client.get(key)
                if not isinstance(payload, bytes):
                    raise SnapshotStoreError(
                        f"Mooncake returned an invalid payload for snapshot object {index}"
                    )
                if not payload:
                    # An empty get can also mask a read failure. The SDK's
                    # existence API uses exact integer 0 for a confirmed miss.
                    try:
                        status = self._client.is_exist(key)
                    except Exception as error:
                        raise SnapshotStoreError(
                            f"Mooncake could not confirm absence of snapshot object {index}"
                        ) from error
                    if type(status) is int and status == 0:
                        raise SnapshotPayloadError(
                            "missing", f"Mooncake snapshot object {index} is missing"
                        )
                    raise SnapshotStoreError(
                        f"Mooncake returned an empty payload for snapshot object {index} "
                        f"(is_exist={status!r})"
                    )
                if len(payload) != size:
                    raise SnapshotPayloadError(
                        "corrupt", f"Mooncake snapshot object {index} has the wrong size"
                    )
                payloads.append(payload)
        return tuple(payloads)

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
        if status != _OBJECT_HAS_LEASE:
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
                pending = next(
                    (
                        (identity, retry)
                        for identity, retry in self._deferred.items()
                        if retry.retries < _MAX_LEASE_RETRIES
                    ),
                    None,
                )
                if self._closed or pending is None:
                    self._retry_thread = None
                    return
                (generation, key), retry = pending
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
            # Public operations reject the closed store and the timer has
            # stopped, so close is now the only caller of the SDK.
            for generation, keys in tuple(self._objects.items()):
                for key in tuple(keys):
                    if (generation, key) not in self._deferred:
                        self._remove_key(generation, key, retries=None)
            for (generation, key), retry in self._deferred.copy().items():
                if retry.ready_at > deadline:
                    break
                remaining = retry.ready_at - monotonic()
                if remaining > 0:
                    sleep(remaining)
                if monotonic() > deadline:
                    break
                self._remove_key(generation, key, retries=None)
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
