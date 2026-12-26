# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Manage a Beam driver server and reap it when its enclosing gate is cancelled."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TextIO

from tests.helpers.processes import stop_process_group


def _stop_remaining_groups(leader_pid: int, *, driver: bool) -> None:
    """Wait for one server group, or the entire private session after driver exit."""
    if sys.platform != "linux":
        return
    session_id = leader_pid if driver else os.getsid(0)
    deadline = time.monotonic() + 5
    while True:
        groups = set()
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            pid = int(entry.name)
            with suppress(ProcessLookupError, FileNotFoundError):
                if os.getsid(pid) != session_id:
                    continue
                group = os.getpgid(pid)
                # A nested server shares the driver's session, never its group.
                if not driver and group != leader_pid:
                    continue
                # An orphaned zombie no longer holds sockets or GPU memory.
                if (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()[0] != b"Z":
                    groups.add(group)
        if not groups:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Beam process groups still alive in session {session_id}: {groups}")
        for group in groups:
            with suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)
        time.sleep(0.02)


@contextmanager
def beam_process(
    command: list[str], *, env: dict[str, str], cwd: Path, log: TextIO, driver: bool = False
) -> Iterator[subprocess.Popen[bytes]]:
    """Give each server its own process group within the driver's session."""
    gated = env.get("VLLM_GR_BEAM_GATE_GROUP") == "1"
    running = False
    terminated = False

    def cancel(signum: int, frame: object) -> None:
        nonlocal terminated
        # Defer cancellation during spawn and cleanup so the session cannot leak.
        terminated = True
        if running:
            raise KeyboardInterrupt("Beam gate cancelled")

    previous = signal.signal(signal.SIGTERM, cancel) if gated else None
    try:
        # The kernel records session membership at spawn, even if the driver
        # dies before it can report a server PID. Standalone servers still own
        # a new session, as does the outer driver.
        nested = gated and not driver
        process = subprocess.Popen(
            command,
            env=env,
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=not nested,
            process_group=0 if nested else None,
        )
        try:
            running = True
            if terminated:
                raise KeyboardInterrupt("Beam gate cancelled during startup")
            yield process
        finally:
            running = False
            # A driver can launch another server before exiting. Reap the entire
            # previous server group here, even if its leader has already exited.
            # Leave the driver enough time to finish the nested server cleanup.
            try:
                stop_process_group(process, timeout=10 if driver else (5 if gated else 30))
            finally:
                if driver or nested:
                    # wait() only reaps the leader. A worker may still hold a
                    # socket after SIGKILL until it finishes exiting.
                    _stop_remaining_groups(process.pid, driver=driver)
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    if terminated:
        raise KeyboardInterrupt("Beam gate cancelled during cleanup")


def run_gate_process(command: list[str], *, cwd: Path, log: Path, timeout: float) -> int:
    env = {**os.environ, "VLLM_GR_BEAM_GATE_GROUP": "1"}
    with (
        log.open("w", encoding="utf-8") as output,
        beam_process(command, cwd=cwd, log=output, env=env, driver=True) as process,
    ):
        return process.wait(timeout=timeout)
