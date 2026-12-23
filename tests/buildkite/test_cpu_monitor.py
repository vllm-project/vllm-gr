# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import json
import os
import runpy
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
SCRIPT = REPO_ROOT / ".buildkite/common/scripts/monitor_cpu.py"


@pytest.fixture  # type: ignore[misc]
def monitor() -> dict[str, Any]:
    scope = runpy.run_path(str(SCRIPT))

    def unavailable() -> NoReturn:
        raise OSError("Memory accounting disabled for isolated CPU regression")

    scope["main"].__globals__["MemoryAccounting"] = unavailable
    return scope


@pytest.mark.parametrize("private", [True, False])  # type: ignore[misc]
def test_v2_membership_and_microsecond_counters(
    tmp_path: Path, monitor: dict[str, Any], private: bool
) -> None:
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    mount = tmp_path / "cgroup"
    leaf = mount if private else mount / "test"
    leaf.mkdir(parents=True)
    (proc / "self/cgroup").write_text("0::/\n" if private else "0::/pods/test\n")
    mount_root = "/" if private else "/pods"
    (proc / "self/mountinfo").write_text(
        f"1 0 0:1 {mount_root} {mount.as_posix()} rw - cgroup2 cgroup rw\n"
    )
    (leaf / "cpu.stat").write_text(
        "usage_usec 3500000\nuser_usec 3000000\nsystem_usec 500000\nthrottled_usec 100000\n"
    )
    assert monitor["Accounting"](proc).read() == (3.5, 3, 0.5, 0.1)


def test_invisible_cgroup_is_rejected(tmp_path: Path, monitor: dict[str, Any]) -> None:
    (tmp_path / "self").mkdir()
    (tmp_path / "self/cgroup").write_text("0::/other\n")
    (tmp_path / "self/mountinfo").write_text(
        "1 0 0:1 /pods /sys/fs/cgroup rw - cgroup2 cgroup rw\n"
    )
    with pytest.raises(OSError, match="not visible"):
        monitor["Accounting"](tmp_path)


def test_v1_counter_units(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "self").mkdir()
    mount = tmp_path / "cpu"
    mount.mkdir()
    (tmp_path / "self/cgroup").write_text("2:cpu,cpuacct:/\n")
    (tmp_path / "self/mountinfo").write_text(
        f"1 0 0:1 / {mount.as_posix()} rw - cgroup cgroup rw,cpu,cpuacct\n"
    )
    (mount / "cpuacct.usage").write_text("3500000000")
    (mount / "cpuacct.stat").write_text("user 300\nsystem 50\n")
    (mount / "cpu.stat").write_text("throttled_time 100000000\n")
    monkeypatch.setattr(os, "sysconf", lambda _: 100, raising=False)
    assert monitor["Accounting"](tmp_path).read() == (3.5, 3, 0.5, 0.1)


@pytest.mark.parametrize("field", ["command", "commands"])  # type: ignore[misc]
@pytest.mark.parametrize("artifact", ["existing/*.json", ["existing/*.json"], None])  # type: ignore[misc]
def test_wrapper_preserves_shell_and_artifacts(
    field: str, artifact: str | list[str] | None
) -> None:
    uploader = runpy.run_path(str(SCRIPT.with_name("upload_pipeline.py")))
    original = ['export VALUE="a b"', 'printf "%s" "$${VALUE}"', "false"]
    step: dict[str, Any] = {field: original, "artifact_paths": artifact}
    uploader["_monitor_cpu"](step)
    monitor = (
        "/opt/vllm-gr-cpu-monitor/bin/python -I "
        ".buildkite/common/scripts/monitor_cpu.py --shell " + shlex.quote("\n".join(original))
    )
    wrapped = shlex.split(monitor)
    assert wrapped[-2] == "--shell"
    assert wrapped[0] == "/opt/vllm-gr-cpu-monitor/bin/python"
    assert wrapped[-1] == "\n".join(original)
    lines = step[field].splitlines()
    assert lines[:2] == ["status=0", "legacy_monitor=0"]
    assert f"trap ':' TERM INT\n{monitor} || status=$$?\n" in step[field]
    assert step[field].endswith("exit $$status\n")
    # Ignored TERM/INT dispositions would be inherited by the monitor and its command.
    assert "trap '' TERM" not in step[field] and "trap '' INT" not in step[field]
    assert step["artifact_paths"] == (["existing/*.json"] if artifact else [])


@pytest.mark.parametrize("status", [0, 7])  # type: ignore[misc]
def test_command_exit_status_survives_unavailable_monitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, monitor: dict[str, Any], status: int
) -> None:
    def unavailable() -> NoReturn:
        raise OSError("not mounted")

    monitor["main"].__globals__["Accounting"] = unavailable
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["monitor", "--", sys.executable, "-c", f"raise SystemExit({status})"]
    )
    assert monitor["main"]() == status


def test_render_weighted_summary(tmp_path: Path, monitor: dict[str, Any]) -> None:
    (tmp_path / "cpu.csv").write_text(
        "timestamp,elapsed_seconds,interval_seconds,cores,user_cores,system_cores,throttled_seconds,partial\n0,1,1,2,1.5,.5,0,0\n1,4,3,4,3,1,.1,0\n"
    )
    monitor["summarize"](tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["average_cores"] == 3.5
    assert summary["peak_cores"] == 4


def test_sampling_and_rendering_preserve_failed_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, monitor: dict[str, Any]
) -> None:
    class Counters:
        def read(self) -> tuple[float, float, float, float]:
            return (1.0, 0.7, 0.3, 0.0)

    monitor["main"].__globals__["Accounting"] = Counters
    monitor["main"].__globals__["publish"] = lambda *_: None
    monitor["main"].__globals__["render"] = lambda output, **kwargs: False
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BUILDKITE_JOB_ID", raising=False)
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", "raise SystemExit(9)"])
    assert monitor["main"]() == 9
    output = next((tmp_path / "cpu-metrics/local").iterdir())
    assert (output / "cpu.csv").read_text().count("\n") >= 2
    assert (output / "summary.json").is_file()


def test_snapshot_publishes_unique_artifact_and_job_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, monitor: dict[str, Any]
) -> None:
    (tmp_path / "cpu.png").write_bytes(b"png")
    monitor["publish"].__globals__["render"] = lambda _: None
    calls: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setenv("BUILDKITE_JOB_ID", "example-job")
    monkeypatch.setenv("BUILDKITE_LABEL", "<job & test>")
    monitor["publish"](tmp_path, 60)
    assert calls[0][0][-1].endswith("cpu-60.png")
    assert "cpu-example-job" in calls[1][0]
    assert "artifact://" in calls[1][1]["input"]
    assert "<details><summary>CPU usage: &lt;job &amp; test&gt;</summary>" in calls[1][1]["input"]
    assert not (tmp_path / "cpu-60.png").exists()


def test_termination_forwards_to_command_group(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, monitor: dict[str, Any]
) -> None:
    import signal

    def unavailable() -> NoReturn:
        raise OSError("not mounted")

    class Child:
        pid = 1234

        def wait(self) -> int:
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(handler)
            handler(signal.SIGTERM, None)
            return -signal.SIGTERM

    sent: list[tuple[int, int]] = []
    monitor["main"].__globals__["Accounting"] = unavailable
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["monitor", "--", "unused"])
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: Child())
    monkeypatch.setattr(os, "killpg", lambda *args: sent.append(args), raising=False)
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    assert monitor["main"]() == 143
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())
    assert sent == [(1234, signal.SIGTERM)]


@pytest.mark.parametrize("partial_cores", [0, 99])  # type: ignore[misc]
def test_partial_sample_kept_in_average_but_excluded_from_peak_and_p95(
    tmp_path: Path, monitor: dict[str, Any], partial_cores: int
) -> None:
    (tmp_path / "cpu.csv").write_text(
        "timestamp,elapsed_seconds,interval_seconds,cores,user_cores,system_cores,throttled_seconds,partial\n"
        "0,1,1,4,3,1,0,0\n"
        f"1,1.1,.1,{partial_cores},0,0,0,1\n"
    )
    monitor["summarize"](tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["average_cores"] == pytest.approx((4 + partial_cores * 0.1) / 1.1)
    assert summary["peak_cores"] == summary["p95_cores"] == 4
    assert summary["complete_samples"] == summary["partial_samples"] == 1


def test_short_command_has_no_full_interval_statistics(
    tmp_path: Path, monitor: dict[str, Any]
) -> None:
    (tmp_path / "cpu.csv").write_text(
        "timestamp,elapsed_seconds,interval_seconds,cores,user_cores,system_cores,throttled_seconds,partial\n"
        "0,.1,.1,3,2,1,0,1\n"
    )
    monitor["summarize"](tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["average_cores"] == pytest.approx(3)
    assert summary["peak_cores"] is None
    assert summary["p95_cores"] is None


def test_publish_uploads_existing_chart_without_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, monitor: dict[str, Any]
) -> None:
    (tmp_path / "cpu.png").write_bytes(b"prepared")
    rendered: list[bool] = []
    monitor["publish"].__globals__["render"] = lambda _: rendered.append(True)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    monitor["publish"](tmp_path, "final")
    assert rendered == []
    assert not (tmp_path / "cpu-final.png").exists()
    assert (tmp_path / "cpu.png").read_bytes() == b"prepared"


@pytest.mark.parametrize("pipefail,expected", [(False, 0), (True, 1)])  # type: ignore[misc]
def test_wrapper_respects_configured_shell_pipeline_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    monitor: dict[str, Any],
    pipefail: bool,
    expected: int,
) -> None:
    bash = (
        str(Path("C:/Program Files/Git/bin/bash.exe"))
        if sys.platform == "win32"
        else shutil.which("bash")
    )
    if not bash or not Path(bash).is_file():
        pytest.skip("Bash is required for shell semantics regression")

    assert bash is not None

    def unavailable() -> NoReturn:
        raise OSError("not mounted")

    monitor["main"].__globals__["Accounting"] = unavailable
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(
        "BUILDKITE_SHELL", shlex.quote(bash) + (" -eo pipefail -c" if pipefail else " -e -c")
    )
    monkeypatch.setattr(sys, "argv", ["monitor", "--shell", "false | true"])
    assert monitor["main"]() == expected


@pytest.mark.parametrize("shell", [None, "", "   ", "\t"])  # type: ignore[misc]
def test_default_shell_matches_buildkite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, monitor: dict[str, Any], shell: str | None
) -> None:
    if shell is None:
        monkeypatch.delenv("BUILDKITE_SHELL", raising=False)
    else:
        monkeypatch.setenv("BUILDKITE_SHELL", shell)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["monitor", "--shell", "echo example"])

    def unavailable() -> NoReturn:
        raise OSError("not mounted")

    monitor["main"].__globals__["Accounting"] = unavailable
    calls: list[list[str]] = []

    class Child:
        def wait(self) -> int:
            return 0

    def spawn(command: list[str], **kwargs: Any) -> Child:
        calls.append(command)
        return Child()

    monkeypatch.setattr(subprocess, "Popen", spawn)
    assert monitor["main"]() == 0
    assert calls == [["/bin/bash", "-e", "-c", "echo example"]]


@pytest.mark.parametrize("v2_stat", [None, "nr_periods 0\n", "usage_usec 99000000\n"])  # type: ignore[misc]
def test_hybrid_cgroups_use_v1_without_v2_cpu_accounting(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    v2_stat: str | None,
) -> None:
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    v1, v2, unrelated = (tmp_path / name for name in ("v1", "v2", "unrelated"))
    for directory in (v1, v2, unrelated):
        directory.mkdir()
    (proc / "self/cgroup").write_text("0::/\n2:cpu,cpuacct:/\n")
    (proc / "self/mountinfo").write_text(
        f"1 0 0:1 / {v2.as_posix()} rw - cgroup2 cgroup rw\n"
        f"2 0 0:2 / {v1.as_posix()} rw - cgroup cgroup rw,cpu,cpuacct\n"
        f"3 0 0:2 /other {unrelated.as_posix()} rw - cgroup cgroup rw,cpuacct\n"
    )
    if v2_stat is not None:
        (v2 / "cpu.stat").write_text(v2_stat)
    (v1 / "cpuacct.usage").write_text("2000000000")
    (v1 / "cpuacct.stat").write_text("user 150\nsystem 50\n")
    monkeypatch.setattr(os, "sysconf", lambda _: 100, raising=False)
    assert monitor["Accounting"](proc).read() == (2, 1.5, 0.5, 0)


def test_empty_csv_does_not_render_or_import_matplotlib(
    tmp_path: Path,
    monitor: dict[str, Any],
) -> None:
    (tmp_path / "cpu.csv").write_text("interval_seconds,cores,partial\n")
    assert monitor["render"](tmp_path) is False


@pytest.mark.parametrize("duration", [0, 1])  # type: ignore[misc]
def test_summary_zero_duration_and_nearest_rank_p95(
    tmp_path: Path,
    monitor: dict[str, Any],
    duration: int,
) -> None:
    (tmp_path / "cpu.csv").write_text(
        "interval_seconds,cores,partial\n"
        + "".join(f"{duration},{value},0\n" for value in range(1, 21))
    )
    monitor["summarize"](tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["p95_cores"] == 19
    assert summary["average_cores"] == (10.5 if duration else None)


def test_png_in_isolated_monitor_environment(tmp_path: Path) -> None:
    interpreter = Path("/opt/vllm-gr-cpu-monitor/bin/python")
    if not interpreter.is_file():
        pytest.importorskip("matplotlib")
        interpreter = Path(sys.executable)
    (tmp_path / "cpu.csv").write_text(
        "elapsed_seconds,interval_seconds,cores,user_cores,system_cores,throttled_seconds,partial\n"
        "1,1,2,1,1,0,0\n"
    )
    code = (
        "import runpy; from pathlib import Path; "
        f"assert runpy.run_path({str(SCRIPT)!r})['render'](Path({str(tmp_path)!r}))"
    )
    subprocess.run([str(interpreter), "-I", "-c", code], check=True, timeout=30)
    assert (tmp_path / "cpu.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("end", [10.0, 12.0])  # type: ignore[misc]
def test_first_interval_uses_initial_counter_timestamp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    monitor: dict[str, Any],
    end: float,
) -> None:
    counters = iter([(0, 0, 0, 0), (4, 3, 1, 0)])
    clock = iter([10.0, end, end])
    scope = monitor["main"].__globals__
    scope["Accounting"] = lambda: SimpleNamespace(read=lambda: next(counters))
    scope["time"] = SimpleNamespace(monotonic=lambda: next(clock), time=time.time)
    scope["render"] = lambda output, **kwargs: False
    scope["publish"] = lambda *args, **kwargs: None

    class Thread:
        def __init__(self, target: Any, **kwargs: Any) -> None:
            self.target = target

        def start(self) -> None:
            pass

        def join(self, **kwargs: Any) -> None:
            if self.target.__name__ == "sample":
                self.target()

        def is_alive(self) -> bool:
            return False

    scope["threading"] = SimpleNamespace(Event=threading.Event, Thread=Thread)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: SimpleNamespace(wait=lambda: 7))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "")
    monkeypatch.setattr(sys, "argv", ["monitor", "--", "unused"])
    assert monitor["main"]() == 7
    output = next((tmp_path / "cpu-metrics/local").iterdir())
    if end > 10:
        summary = json.loads((output / "summary.json").read_text())
        assert summary["duration_seconds"] == 2
        assert summary["average_cores"] == 2
    else:
        assert not (output / "summary.json").exists()


def test_plotting_failure_keeps_numeric_summary(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "cpu.csv").write_text("interval_seconds,cores,partial\n1,2,0\n")
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.delitem(sys.modules, "matplotlib.backends.backend_agg", raising=False)
    monkeypatch.delitem(sys.modules, "matplotlib.figure", raising=False)
    with pytest.raises(ModuleNotFoundError):
        monitor["render"](tmp_path)
    assert json.loads((tmp_path / "summary.json").read_text())["average_cores"] == 2


@pytest.mark.parametrize("controller", ["", "cpuacct"])  # type: ignore[misc]
@pytest.mark.parametrize("reverse", [False, True])  # type: ignore[misc]
def test_private_mount_selection_is_independent_of_order(
    tmp_path: Path,
    monitor: dict[str, Any],
    controller: str,
    reverse: bool,
) -> None:
    (tmp_path / "self").mkdir()
    root, bind = tmp_path / "root", tmp_path / "bind"
    for mount in (root, bind):
        mount.mkdir()
        names = ("cpu.stat",) if not controller else ("cpuacct.usage", "cpuacct.stat")
        for name in names:
            (mount / name).write_text("usage_usec 1000000\n" if not controller else "0")
    fs = "cgroup2 cgroup rw" if not controller else "cgroup cgroup rw,cpuacct"
    lines = [
        f"1 0 0:1 / {root.as_posix()} rw - {fs}\n",
        f"2 0 0:1 /other {bind.as_posix()} rw - {fs}\n",
    ]
    (tmp_path / "self/cgroup").write_text("0::/\n" if not controller else "2:cpuacct:/\n")
    (tmp_path / "self/mountinfo").write_text("".join(reversed(lines) if reverse else lines))
    assert monitor["Accounting"](tmp_path).paths[controller] == root


@pytest.mark.parametrize("controllers", [None, "memory pids", "cpu memory"])  # type: ignore[misc]
def test_hybrid_v2_usage_requires_cpu_controller(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    controllers: str | None,
) -> None:
    (tmp_path / "self").mkdir()
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    v1.mkdir()
    v2.mkdir()
    (tmp_path / "self/cgroup").write_text("0::/\n2:cpu,cpuacct:/\n")
    (tmp_path / "self/mountinfo").write_text(
        f"1 0 0:1 / {v2.as_posix()} rw - cgroup2 cgroup rw\n"
        f"2 0 0:2 / {v1.as_posix()} rw - cgroup cgroup rw,cpu,cpuacct\n"
    )
    (v1 / "cpuacct.usage").write_text("2000000000")
    (v1 / "cpuacct.stat").write_text("user 150\nsystem 50\n")
    (v1 / "cpu.stat").write_text("throttled_time 300000000")
    (v2 / "cpu.stat").write_text("usage_usec 99000000\n")
    if controllers is not None:
        (v2 / "cgroup.controllers").write_text(controllers)
    monkeypatch.setattr(os, "sysconf", lambda _: 100, raising=False)
    expected = (99, 0, 0, 0) if controllers == "cpu memory" else (2, 1.5, 0.5, 0.3)
    assert monitor["Accounting"](tmp_path).read() == expected


@pytest.mark.parametrize("phase", [0, 1])  # type: ignore[misc]
@pytest.mark.parametrize("timeout", [False, True])  # type: ignore[misc]
def test_publish_failures_log_reason_and_clean_snapshot(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    phase: int,
    timeout: bool,
) -> None:
    (tmp_path / "cpu.png").write_bytes(b"png")
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    count = 0

    def fail(command: list[str], **kwargs: Any) -> None:
        nonlocal count
        current, count = count, count + 1
        if current == phase:
            if timeout:
                raise subprocess.TimeoutExpired(command, 20, stderr=b"upload stalled")
            raise subprocess.CalledProcessError(1, command, stderr="permission denied")

    monkeypatch.setattr(subprocess, "run", fail)
    monitor["publish"](tmp_path, 60)
    assert not (tmp_path / "cpu-60.png").exists()
    assert (tmp_path / "cpu.png").read_bytes() == b"png"
    assert ("upload stalled" if timeout else "permission denied") in capsys.readouterr().err


@pytest.mark.parametrize("spawn_failure", [False, True])  # type: ignore[misc]
def test_signal_during_spawn_is_forwarded_and_handlers_restored(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    spawn_failure: bool,
) -> None:
    import signal

    def unavailable() -> NoReturn:
        raise OSError("not mounted")

    sent: list[tuple[int, int]] = []
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}

    def spawn(*args: Any, **kwargs: Any) -> Any:
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)
        if spawn_failure:
            raise OSError("spawn failed")
        return SimpleNamespace(pid=1234, wait=lambda: -signal.SIGTERM)

    monitor["main"].__globals__["Accounting"] = unavailable
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["monitor", "--", "unused"])
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(os, "killpg", lambda *args: sent.append(args), raising=False)
    if spawn_failure:
        with pytest.raises(OSError, match="spawn failed"):
            monitor["main"]()
        assert not sent
    else:
        assert monitor["main"]() == 143
        assert sent == [(1234, signal.SIGTERM)]
    assert all(signal.getsignal(sig) == handler for sig, handler in before.items())


def test_v1_mount_requires_usage_and_stat(tmp_path: Path, monitor: dict[str, Any]) -> None:
    (tmp_path / "self").mkdir()
    mount = tmp_path / "cpuacct"
    mount.mkdir()
    (mount / "cpuacct.usage").write_text("2000000000")
    (tmp_path / "self/cgroup").write_text("2:cpuacct:/\n")
    (tmp_path / "self/mountinfo").write_text(
        f"1 0 0:1 / {mount.as_posix()} rw - cgroup cgroup rw,cpuacct\n"
    )
    with pytest.raises(OSError, match="not visible"):
        monitor["Accounting"](tmp_path)
