# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Bounded worker-local host DRAM storage."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Lock

from ..store import SnapshotPayloadError, SnapshotStoreError
from . import _validate_read_sizes


class LocalHostSnapshotStore:
    """Retain complete generations until the scheduler asks to discard them."""

    def __init__(self, capacity_bytes: int) -> None:
        if type(capacity_bytes) is not int or capacity_bytes <= 0:
            raise ValueError("local_host capacity_bytes must be a positive integer")
        self._capacity_bytes = capacity_bytes
        self._used_bytes = 0
        self._sizes: dict[str, tuple[int, ...]] = {}
        self._payloads: dict[str, tuple[bytes, ...]] = {}
        self._closed = False
        self._lock = Lock()

    @staticmethod
    def _payload_sizes(payloads: tuple[bytes, ...]) -> tuple[int, ...]:
        if not payloads or any(not isinstance(part, bytes) or not part for part in payloads):
            raise SnapshotStoreError("A snapshot must contain nonempty byte payloads")
        return tuple(map(len, payloads))

    def batch_put(self, generation: str, payloads: tuple[bytes, ...]) -> None:
        with self.reserve(generation, self._payload_sizes(payloads)) as commit:
            commit(payloads)

    @contextmanager
    def reserve(
        self, generation: str, sizes: tuple[int, ...]
    ) -> Iterator[Callable[[tuple[bytes, ...]], None]]:
        """Reserve capacity while the caller stages payloads outside the store lock."""
        _validate_read_sizes(sizes)
        size = sum(sizes)
        with self._lock:
            self._require_open()
            if generation in self._sizes:
                raise SnapshotStoreError("The snapshot generation is already stored or reserved")
            if self._used_bytes + size > self._capacity_bytes:
                raise SnapshotStoreError("The local snapshot store has insufficient capacity")
            self._sizes[generation] = sizes
            self._used_bytes += size
        pending = True

        def commit(payloads: tuple[bytes, ...]) -> None:
            nonlocal pending
            with self._lock:
                self._require_open()
                if not pending or self._payload_sizes(payloads) != sizes:
                    raise SnapshotStoreError("The payload does not match the snapshot reservation")
                self._payloads[generation] = payloads
                pending = False

        try:
            yield commit
        finally:
            with self._lock:
                if pending:
                    pending = False
                    if self._sizes.pop(generation, None) is not None:
                        self._used_bytes -= size

    def batch_get(self, generation: str, sizes: tuple[int, ...]) -> tuple[bytes, ...]:
        with self._lock:
            self._require_open()
            _validate_read_sizes(sizes)
            payloads = self._payloads.get(generation)
            if payloads is None:
                raise SnapshotPayloadError("missing", "A local snapshot is missing")
            recorded = self._sizes[generation]
            if sizes != recorded:
                raise SnapshotStoreError(
                    "The local snapshot payload sizes do not match the request"
                )
            if tuple(map(len, payloads)) != recorded:
                raise SnapshotPayloadError("corrupt", "The stored local snapshot lengths changed")
            return payloads

    def discard(self, generation: str) -> bool:
        with self._lock:
            self._require_open()
            if generation in self._payloads:
                del self._payloads[generation]
                self._used_bytes -= sum(self._sizes.pop(generation))
            elif generation in self._sizes:
                raise SnapshotStoreError("The snapshot generation is still being staged")
        return True

    def _require_open(self) -> None:
        if self._closed:
            raise SnapshotStoreError("The local snapshot store is closed")

    def close(self) -> None:
        with self._lock:
            self._payloads.clear()
            self._sizes.clear()
            self._used_bytes = 0
            self._closed = True
