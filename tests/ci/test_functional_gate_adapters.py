# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Functional adapter failure contracts; no model or accelerator execution."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

from tests.e2e import test_beam_functional_gate as beam
from tests.helpers.beam_server import beam_process

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize(
    "status,report",
    [(1, {"passed": True}), (0, None), (0, {"passed": False}), (0, {"passed": "true"})],
)
def test_beam_rejects_failed_missing_or_invalid_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: int,
    report: dict[str, object] | None,
) -> None:
    def run(command: list[str], **kwargs: object) -> int:
        if report is not None:
            output = Path(command[command.index("--output") + 1])
            (output / "result.json").write_text(json.dumps(report))
        return status

    monkeypatch.setattr(beam, "run_gate_process", run)
    with pytest.raises(AssertionError):
        beam.test_beam_functional("checkpoint", tmp_path)


@pytest.mark.parametrize("scenario", beam.SCENARIOS)
def test_beam_driver_command_and_report(
    scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / scenario
    name = scenario.removesuffix("-graph").replace("-", "_")
    driver = {"checkpoint": "checkpoint_reload", "trie": "trie_reload"}.get(name, name)

    def run(command: list[str], *, log: Path, cwd: Path, timeout: float) -> int:
        expected = [sys.executable, "-m", f"tests.e2e.run_{driver}", "--output", str(output)]
        if scenario.endswith("-graph"):
            expected.append("--graph")
        assert command == expected
        assert (cwd / "tests" / "e2e" / f"run_{driver}.py").is_file()
        assert log == output / "driver.log"
        assert timeout == 3600
        (output / "result.json").write_text(json.dumps({"passed": True}))
        return 0

    monkeypatch.setattr(beam, "run_gate_process", run)
    beam.test_beam_functional(scenario, tmp_path)


@pytest.mark.skipif(sys.platform != "linux", reason="Worker liveness check uses /proc")
@pytest.mark.parametrize("leader_exits", [False, True])
def test_gated_server_releases_workers_before_next_launch(
    tmp_path: Path, leader_exits: bool
) -> None:
    ready = tmp_path / "worker.json"
    worker = (
        "import json, os, signal, socket, time\nfrom pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "listener = socket.socket(); listener.bind(('127.0.0.1', 0)); listener.listen()\n"
        "Path('pid.tmp').write_text(json.dumps([os.getpid(), listener.getsockname()[1]]))\n"
        "Path('pid.tmp').replace('worker.json')\n"
        "deadline = time.monotonic() + 60\n"
        "while not Path('cleanup').exists() and time.monotonic() < deadline: time.sleep(0.05)\n"
    )
    server = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', sys.argv[1]])\n"
        + ("" if leader_exits else "time.sleep(60)\n")
    )
    env = {**os.environ, "VLLM_GR_BEAM_GATE_GROUP": "1"}
    previous = signal.getsignal(signal.SIGTERM)
    try:
        with (
            (tmp_path / "server.log").open("w") as log,
            beam_process(
                [sys.executable, "-c", server, worker], env=env, cwd=tmp_path, log=log
            ) as child,
        ):
            deadline = time.monotonic() + 10
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            pid, port = json.loads(ready.read_text())
            if leader_exits:
                assert child.wait(timeout=5) == 0

        # The next server can start immediately. No grace period outside the context.
        with socket.socket() as check:
            check.bind(("127.0.0.1", port))
        assert signal.getsignal(signal.SIGTERM) == previous
        assert child.poll() is not None
        # The driver is still running here. A zombie no longer owns GPU memory.
        stat = Path(f"/proc/{pid}/stat")
        with suppress(FileNotFoundError, ProcessLookupError):
            assert stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    finally:
        # Release the test worker even when exercising a broken cleanup path.
        (tmp_path / "cleanup").touch()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process group and socket contract")
@pytest.mark.parametrize("mode", ["timeout", "cancel", "crash", "stalled"])
def test_beam_server_pid_and_port_released(tmp_path: Path, mode: str) -> None:
    from tests.helpers.paths import REPO_ROOT

    listener = tmp_path / "listener.py"
    listener.write_text(
        "import json, os, socket, time\nfrom pathlib import Path\n"
        "s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen()\n"
        "Path('pid.tmp').write_text(json.dumps([os.getpid(), s.getsockname()[1]]))\n"
        "Path('pid.tmp').replace('pid.json')\n"
        "deadline = time.monotonic() + 60\n"
        "while not Path('cleanup').exists() and time.monotonic() < deadline: time.sleep(0.05)\n"
    )
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import os, signal, sys, time\nfrom pathlib import Path\n"
        "from tests.helpers.beam_server import beam_process\n"
        "with open('server.log', 'w') as log, beam_process("
        "[sys.executable, 'listener.py'], env=dict(os.environ), cwd=Path.cwd(), log=log):\n"
        "    while not Path('pid.json').exists(): time.sleep(0.01)\n"
        f"    if {mode!r} == 'crash': os._exit(17)\n"
        f"    if {mode!r} == 'stalled': os.kill(os.getpid(), signal.SIGSTOP)\n"
        "    time.sleep(120)\n"
    )
    deadline = 3 if mode in ("timeout", "stalled") else 60
    launch = (
        "import subprocess, sys\nfrom pathlib import Path\n"
        "from tests.helpers.beam_server import run_gate_process\n"
        "try:\n    sys.exit(run_gate_process([sys.executable, 'driver.py'], cwd=Path.cwd(), "
        f"log=Path('driver.log'), timeout={deadline}))\n"
        "except subprocess.TimeoutExpired: sys.exit(10)\nexcept KeyboardInterrupt: sys.exit(11)"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    with subprocess.Popen([sys.executable, "-c", launch], cwd=tmp_path, env=env) as gate:
        try:
            ready = tmp_path / "pid.json"
            until = time.monotonic() + 15
            while not ready.exists() and gate.poll() is None and time.monotonic() < until:
                time.sleep(0.05)
            pid, port = json.loads(ready.read_text())
            if mode == "cancel":
                gate.send_signal(signal.SIGTERM)
            expected = {"timeout": 10, "cancel": 11, "crash": 17, "stalled": 10}
            assert gate.wait(timeout=20) == expected[mode]
            try:
                state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            except (FileNotFoundError, ProcessLookupError):
                pass
            else:
                # Orphans may wait briefly for init to reap them.
                assert state == "Z", f"server {pid} still running after {mode}"
            with socket.socket() as check:
                check.bind(("127.0.0.1", port))
        finally:
            (tmp_path / "cleanup").touch()
            if gate.poll() is None:
                gate.terminate()
                gate.wait(timeout=20)
