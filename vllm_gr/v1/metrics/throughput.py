# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Count prompt rows over a sliding 100 ms window in the dispatch process."""

from __future__ import annotations

import atexit
import hashlib
import logging
import mmap
import os
import socket
import struct
import tempfile
from pathlib import Path
from time import monotonic_ns

logger = logging.getLogger(__name__)


class SharedPromptSampleWindow:
    """Instance/model window shared by EngineCores, updated at dispatch time.

    File locking orders writers and a fixed ring bounds memory. No SDK, GPU
    operations or asynchronous reporter timestamps participate in this count.
    """

    WINDOW_NS = 100_000_000
    HEADER = struct.Struct("<5Q")  # head, size, rows, last clock, invalid-until
    EVENT = struct.Struct("<2Q")  # monotonic time, input rows

    def __init__(
        self, model: str, instance_id: str, directory: Path | None = None, capacity: int = 4096
    ):
        if capacity < 1:
            raise ValueError("shared window capacity must be positive")
        if not instance_id:
            raise ValueError("shared window requires a serving instance ID")
        self.capacity = capacity
        namespace = "\0".join(
            (
                socket.gethostname(),
                str(os.getuid()),
                instance_id,
                os.getenv("VLLM_GR_METRICS_PREFIX", "vllm_gr"),
                model,
                str(capacity),
            )
        )
        key = hashlib.sha256(namespace.encode()).hexdigest()
        if directory is None:
            configured = os.getenv("VLLM_GR_METRICS_SHARED_DIR")
            base = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
            directory = Path(configured) if configured else base / f"vllm_gr_metrics_{os.getuid()}"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = directory / f"prompt_100ms_v1_{key}"
        self._pid: int | None = None
        self._fd: int | None = None
        self._map: mmap.mmap | None = None
        self._open()

    def _open(self) -> None:
        import fcntl

        self._fcntl = fcntl
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        self._fd = fd
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            size = self.HEADER.size + self.capacity * self.EVENT.size
            if os.fstat(fd).st_size != size:
                os.ftruncate(fd, 0)
                os.ftruncate(fd, size)
            self._map = mmap.mmap(fd, size)
            self._pid = os.getpid()
        except Exception:
            self.close()
            raise
        finally:
            if self._fd is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)

    def observe(self, rows: int) -> int | None:
        if rows < 1:
            raise ValueError("shared window rows must be positive")
        if self._pid != os.getpid():
            # Forked processes need separate open-file descriptions for flock.
            self.close()
            self._open()
        fd, data = self._fd, self._map
        if fd is None or data is None:
            raise RuntimeError("shared window has been closed")
        self._fcntl.flock(fd, self._fcntl.LOCK_EX)
        try:
            now = monotonic_ns()
            head, size, total, last, invalid = self.HEADER.unpack_from(data)
            if head >= self.capacity or size > self.capacity:
                raise ValueError("invalid shared window header")
            if now < last:
                head = size = total = invalid = 0
            cutoff = now - self.WINDOW_NS
            while size:
                stamp, count = self.EVENT.unpack_from(
                    data, self.HEADER.size + head * self.EVENT.size
                )
                if stamp > cutoff:
                    break
                total -= count
                head = (head + 1) % self.capacity
                size -= 1
            if size == self.capacity:
                # A missing event invalidates the aggregate until it expires.
                self.HEADER.pack_into(data, 0, head, size, total, now, now + self.WINDOW_NS)
                return None
            index = (head + size) % self.capacity
            self.EVENT.pack_into(data, self.HEADER.size + index * self.EVENT.size, now, rows)
            total += rows
            self.HEADER.pack_into(data, 0, head, size + 1, total, now, invalid)
            return total if now >= invalid else None
        finally:
            self._fcntl.flock(fd, self._fcntl.LOCK_UN)

    def close(self) -> None:
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        self._pid = None


_shared_windows: dict[tuple[str, str], SharedPromptSampleWindow | None] = {}


def observe_total_prompt_samples(rows: int, model: str, instance_id: str) -> int | None:
    key = (instance_id, model)
    try:
        if key not in _shared_windows:
            _shared_windows[key] = SharedPromptSampleWindow(model, instance_id)
        window = _shared_windows[key]
        return window.observe(rows) if window is not None else None
    except Exception:
        window = _shared_windows.get(key)
        _shared_windows[key] = None
        logger.exception("GR shared 100 ms window unavailable; aggregate metric disabled")
        if window is not None:
            try:
                window.close()
            except Exception:
                logger.exception("GR shared 100 ms window cleanup failed; inference continues")
        return None


def _close_shared_windows() -> None:
    for window in _shared_windows.values():
        if window is not None:
            window.close()
    _shared_windows.clear()


atexit.register(_close_shared_windows)
