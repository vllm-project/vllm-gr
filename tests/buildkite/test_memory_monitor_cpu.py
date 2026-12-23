# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False
"""Container RAM accounting, job attribution and nonfatal CI integration."""

import csv
import errno
import json
import os
import runpy
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, NoReturn

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]
SCRIPT = REPO_ROOT / ".buildkite/common/scripts/monitor_cpu.py"


def subprocess_env() -> dict[str, str]:
    """Keep host Buildkite job context from changing the monitor's output path."""
    env = dict(os.environ)
    env.pop("BUILDKITE_JOB_ID", None)
    return env


@pytest.fixture
def monitor() -> dict[str, Any]:
    return runpy.run_path(str(SCRIPT))


def tree(tmp: Path, version: int, private: bool = True) -> tuple[Path, Path]:
    proc = tmp / "proc"
    (proc / "self").mkdir(parents=True)
    mount = tmp / "memory group"
    leaf = mount if private else mount / "job"
    leaf.mkdir(parents=True)
    member = "/" if private else "/pods/job"
    root = "/" if private else "/pods"
    escaped = mount.as_posix().replace(" ", r"\040")
    (proc / "self/cgroup").write_text(f"0::{member}\n" if version == 2 else f"3:memory:{member}\n")
    fs = "cgroup2 cgroup rw" if version == 2 else "cgroup cgroup rw,memory"
    (proc / "self/mountinfo").write_text(f"1 0 0:1 {root} {escaped} rw - {fs}\n")
    (leaf / ("memory.current" if version == 2 else "memory.usage_in_bytes")).write_text("64")
    return proc, leaf


def snapshot(**changes: Any) -> dict[str, Any]:
    return {
        "usage_bytes": 64,
        "limit_bytes": 256,
        "limit_state": "finite",
        "kernel_peak_bytes": 512,
        "oom_total": 5,
        "oom_kill_total": 2,
        "oom_group_kill_total": None,
        "limit_hits_total": 8,
        "cgroup_version": 2,
        "cgroup_path": "/container",
        "error": "",
        **changes,
    }


def write_memory(path: Path, rows: list[dict[str, Any]]) -> None:
    with (path / "memory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["elapsed_seconds", *snapshot(), "partial"])
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow(
                {"elapsed_seconds": index, **row, "partial": int(index == len(rows) - 1)}
            )


@pytest.mark.parametrize("private", [False, True])
def test_v2_memory_gauges_and_events(
    tmp_path: Path, monitor: dict[str, Any], private: bool
) -> None:
    proc, leaf = tree(tmp_path, 2, private)
    (leaf / "memory.max").write_text("256")
    (leaf / "memory.peak").write_text("512")
    (leaf / "memory.events").write_text("low 0\nmax 8\noom 5\noom_kill 2\n")
    assert monitor["MemoryAccounting"](proc).read() == snapshot(cgroup_path=str(leaf))
    with pytest.raises(OSError, match="CPU cgroup"):
        monitor["Accounting"](proc)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("limit", ["finite", "unlimited", "missing"])
def test_memory_limits_and_optional_fields(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    version: int,
    limit: str,
) -> None:
    page = 4096
    monkeypatch.setattr(os, "sysconf", lambda _: page, raising=False)
    proc, leaf = tree(tmp_path, version)
    if limit != "missing":
        if version == 2:
            name = "memory.max"
            value = "max" if limit == "unlimited" else "256"
        else:
            name = "memory.limit_in_bytes"
            value = "256" if limit == "finite" else str(((2**63 - 1) // page) * page)
        (leaf / name).write_text("256" if limit == "finite" else value)
    result = monitor["MemoryAccounting"](proc).read()
    assert result["limit_state"] == ("unavailable" if limit == "missing" else limit)
    assert result["limit_bytes"] == (256 if limit == "finite" else None)
    assert result["kernel_peak_bytes"] is None
    assert result["oom_total"] is result["oom_kill_total"] is result["limit_hits_total"] is None
    assert result["error"] == ""


@pytest.mark.parametrize("private", [False, True])
def test_v1_limit_hits_are_not_oom_kills(
    tmp_path: Path, monitor: dict[str, Any], private: bool
) -> None:
    proc, leaf = tree(tmp_path, 1, private)
    (leaf / "memory.failcnt").write_text("11")
    (leaf / "memory.max_usage_in_bytes").write_text("500")
    (leaf / "memory.oom_control").write_text("oom_kill_disable 0\nunder_oom 0\n")
    reader = monitor["MemoryAccounting"](proc)
    result = reader.read()
    assert result["limit_hits_total"] == 11
    assert result["oom_total"] is result["oom_kill_total"] is None
    assert result["kernel_peak_bytes"] == 500
    (leaf / "memory.oom_control").write_text("oom_kill_disable 0\nunder_oom 0\noom_kill 3\n")
    assert reader.read()["oom_kill_total"] == 3


@pytest.mark.parametrize("controllers", [None, "cpu", "cpu memory"])
def test_hybrid_memory_controller_selection(
    tmp_path: Path, monitor: dict[str, Any], controllers: str | None
) -> None:
    proc, v2 = tree(tmp_path, 2)
    v1 = tmp_path / "v1"
    v1.mkdir()
    (v1 / "memory.usage_in_bytes").write_text("99")
    (proc / "self/cgroup").write_text("0::/\n3:memory:/\n")
    with (proc / "self/mountinfo").open("a") as stream:
        stream.write(f"2 0 0:2 / {v1} rw - cgroup cgroup rw,memory\n")
    if controllers is not None:
        (v2 / "cgroup.controllers").write_text(controllers)
    reader = monitor["MemoryAccounting"](proc)
    expected = 2 if controllers == "cpu memory" else 1
    assert reader.version == expected
    assert reader.read()["usage_bytes"] == (64 if expected == 2 else 99)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_memory_mount_prefers_namespace_root(
    tmp_path: Path, monitor: dict[str, Any], version: int, reverse: bool
) -> None:
    proc, root = tree(tmp_path, version)
    bind = tmp_path / "bind"
    bind.mkdir()
    (bind / ("memory.current" if version == 2 else "memory.usage_in_bytes")).write_text("999")
    info = proc / "self/mountinfo"
    fs = "cgroup2 cgroup rw" if version == 2 else "cgroup cgroup rw,memory"
    lines = [info.read_text(), f"2 0 0:2 /other {bind} rw - {fs}\n"]
    info.write_text("".join(reversed(lines) if reverse else lines))
    assert monitor["MemoryAccounting"](proc).path == root


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("wrong_root", ["/..", "/sibling"])
@pytest.mark.parametrize("with_exact", [False, True])
def test_memory_mount_rejects_roots_above_or_beside_membership(
    tmp_path: Path,
    monitor: dict[str, Any],
    version: int,
    wrong_root: str,
    with_exact: bool,
) -> None:
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    name = "memory.current" if version == 2 else "memory.usage_in_bytes"
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    (wrong / name).write_text("128")
    exact = tmp_path / "memory group"
    exact.mkdir()
    (exact / name).write_text("64")
    fs = "cgroup2 cgroup rw" if version == 2 else "cgroup cgroup rw,memory"
    mountinfo = f"1 0 0:1 {wrong_root} {wrong} rw - {fs}\n"
    if with_exact:
        escaped_exact = exact.as_posix().replace(" ", r"\040")
        mountinfo += f"2 0 0:2 / {escaped_exact} rw - {fs}\n"
    (proc / "self/cgroup").write_text("0::/\n" if version == 2 else "3:memory:/\n")
    (proc / "self/mountinfo").write_text(mountinfo)
    if with_exact:
        assert monitor["MemoryAccounting"](proc).read()["usage_bytes"] == 64
    else:
        with pytest.raises(OSError, match="memory cgroup"):
            monitor["MemoryAccounting"](proc)


@pytest.mark.parametrize(
    "filename,raw", [("memory.max", "oops"), ("memory.peak", "max"), ("memory.events", "oom -1")]
)
def test_invalid_optional_field_is_unavailable_and_warned_once(
    tmp_path: Path,
    monitor: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    filename: str,
    raw: str,
) -> None:
    proc, leaf = tree(tmp_path, 2)
    (leaf / filename).write_text(raw)
    reader = monitor["MemoryAccounting"](proc)
    for _ in range(2):
        result = reader.read()
        assert result["usage_bytes"] == 64
        assert filename in result["error"]
    assert capsys.readouterr().err.count(filename) == 1


def test_memory_permission_failure_preserves_usage(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    proc, leaf = tree(tmp_path, 2)
    read = Path.read_text

    def denied(path: Path, *args: Any, **kwargs: Any) -> str:
        if path == leaf / "memory.max":
            raise PermissionError("denied")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", denied)
    result = monitor["MemoryAccounting"](proc).read()
    assert result["usage_bytes"] == 64 and result["limit_state"] == "unavailable"
    assert "denied" in result["error"]


@pytest.mark.parametrize("raw", ["-1", "invalid"])
def test_invalid_usage_rejects_sample(tmp_path: Path, monitor: dict[str, Any], raw: str) -> None:
    proc, leaf = tree(tmp_path, 2)
    (leaf / "memory.current").write_text(raw)
    with pytest.raises(ValueError):
        monitor["MemoryAccounting"](proc).read()


def test_missing_memory_controller_rejected(tmp_path: Path, monitor: dict[str, Any]) -> None:
    proc, leaf = tree(tmp_path, 2)
    (leaf / "memory.current").unlink()
    with pytest.raises(OSError, match="memory cgroup"):
        monitor["MemoryAccounting"](proc)


def test_job_peak_and_events_exclude_cgroup_history(
    tmp_path: Path, monitor: dict[str, Any]
) -> None:
    write_memory(tmp_path, [snapshot(), snapshot(usage_bytes=100, oom_total=7, oom_kill_total=3)])
    monitor["summarize"](tmp_path)
    result = json.loads((tmp_path / "summary.json").read_text())["memory"]
    assert result["sampled_peak_bytes"] == 100
    assert result["kernel_peak_bytes"] == 512
    assert result["events"] == {"oom": 2, "oom_kill": 1, "oom_group_kill": None, "limit_hits": 0}
    assert "not the job window" in result["kernel_peak_scope"]


@pytest.mark.parametrize(
    "values,expected",
    [([4, 6, 7], 3), ([4, 3, 5], None), ([4, "", 5], None), (["", 5], None), ([4, ""], None)],
)
def test_event_reset_or_missing_sample_is_not_zero(
    monitor: dict[str, Any], values: list[Any], expected: int | None
) -> None:
    assert monitor["event_delta"]([{"count": str(v)} for v in values], "count") == expected


def test_cpu_and_memory_summaries_coexist(tmp_path: Path, monitor: dict[str, Any]) -> None:
    (tmp_path / "cpu.csv").write_text("interval_seconds,cores,partial\n1,2,0\n")
    write_memory(tmp_path, [snapshot()])
    monitor["summarize"](tmp_path)
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["average_cores"] == result["peak_cores"] == 2
    assert result["memory"]["last_usage_bytes"] == 64


@pytest.mark.parametrize("status", [0, 7])
def test_memory_only_short_command_and_exit_code(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    def unavailable() -> NoReturn:
        raise OSError("no CPU counters")

    class Memory:
        def __init__(self) -> None:
            self.first = True

        def read(self) -> dict[str, Any]:
            value = snapshot(
                usage_bytes=64 if self.first else 100, oom_total=5 if self.first else 7
            )
            self.first = False
            return value

    scope = monitor["main"].__globals__
    scope["Accounting"], scope["MemoryAccounting"] = unavailable, Memory
    scope["render_memory"] = lambda _, **kwargs: False
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BUILDKITE_JOB_ID", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["monitor", "--", sys.executable, "-c", f"raise SystemExit({status})"]
    )
    assert monitor["main"]() == status
    output = next((tmp_path / "cpu-metrics/local").iterdir())
    rows = list(csv.DictReader((output / "memory.csv").open()))
    assert len(rows) >= 2 and rows[-1]["partial"] == "1"
    result = json.loads((output / "summary.json").read_text())["memory"]
    assert result["sampled_peak_bytes"] == 100 and result["events"]["oom"] == 2


@pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX RLIMIT_NOFILE")
def test_low_descriptor_limit_still_launches_child_and_samples(tmp_path: Path) -> None:
    command_code = (
        "from pathlib import Path; p=Path('launched'); "
        "p.write_text(p.read_text()+'x' if p.exists() else 'x'); raise SystemExit(7)"
    )
    runner = tmp_path / "runner.py"
    runner.write_text(
        "\n".join(
            [
                "import fcntl, os, resource, runpy, sys",
                f"monitor = runpy.run_path({str(SCRIPT)!r})",
                "scope = monitor['main'].__globals__",
                "class CPU:",
                "    def read(self):",
                "        return (1, 1, 0, 0)",
                "class Memory:",
                "    def read(self):",
                f"        return {snapshot()!r}",
                "scope['Accounting'] = CPU",
                "scope['MemoryAccounting'] = Memory",
                "scope['render'] = scope['render_memory'] = lambda *a, **k: False",
                "def open_fds():",
                "    count = 0",
                "    for fd in range(1024):",
                "        try:",
                "            fcntl.fcntl(fd, fcntl.F_GETFD)",
                "        except OSError:",
                "            pass",
                "        else:",
                "            count += 1",
                "    return count",
                "_, hard = resource.getrlimit(resource.RLIMIT_NOFILE)",
                "resource.setrlimit(resource.RLIMIT_NOFILE, (open_fds() + 3, hard))",
                f"sys.argv = ['monitor', '--', sys.executable, '-c', {command_code!r}]",
                "raise SystemExit(monitor['main']())",
            ]
        )
        + "\n"
    )
    result = subprocess.run(
        [sys.executable, str(runner)],
        cwd=tmp_path,
        env=subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 7, (result.returncode, result.stderr[-2000:])
    assert (tmp_path / "launched").read_text() == "x"
    output = next((tmp_path / "cpu-metrics/local").iterdir())
    for name in ("cpu.csv", "memory.csv"):
        rows = list(csv.DictReader((output / name).open()))
        assert rows and rows[-1]["partial"] == "1"


def test_command_starts_before_monitoring_workers_when_task_slots_are_limited(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    scope = monitor["main"].__globals__
    real_thread = threading.Thread
    real_popen = subprocess.Popen
    slots = [2]
    started_workers: list[str] = []
    launched: list[Any] = []

    class CPU:
        def read(self) -> tuple[int, int, int, int]:
            return (1, 1, 0, 0)

    class Memory:
        def read(self) -> dict[str, Any]:
            return snapshot()

    class Thread:
        def __init__(self, target: Any, **kwargs: Any) -> None:
            self.target = target
            self.thread = real_thread(target=target, **kwargs)

        def start(self) -> None:
            if slots[0] <= 0:
                raise RuntimeError("can't start new thread")
            slots[0] -= 1
            started_workers.append(self.target.__name__)
            self.thread.start()

        def join(self, timeout: float | None = None) -> None:
            self.thread.join(timeout=timeout)

        def is_alive(self) -> bool:
            return self.thread.is_alive()

    def limited_popen(*args: Any, **kwargs: Any) -> Any:
        if slots[0] <= 0:
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        slots[0] -= 1
        child = real_popen(*args, **kwargs)
        launched.append(child)
        return child

    scope["Accounting"], scope["MemoryAccounting"] = CPU, Memory
    scope["render"] = scope["render_memory"] = lambda *args, **kwargs: False
    monkeypatch.setattr(scope["threading"], "Thread", Thread)
    monkeypatch.setattr(subprocess, "Popen", limited_popen)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BUILDKITE_JOB_ID", raising=False)
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", "raise SystemExit(7)"])
    assert monitor["main"]() == 7
    assert len(launched) == 1
    assert started_workers == ["sample"]
    assert slots[0] == 0


@pytest.mark.parametrize("failed", ["cpu", "memory"])
def test_sampler_failure_does_not_stop_other_metric_or_command(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch, failed: str
) -> None:
    class CPU:
        calls = 0

        def read(self) -> tuple[int, int, int, int]:
            self.calls += 1
            if failed == "cpu" and self.calls > 1:
                raise OSError("CPU disappeared")
            return (1, 1, 0, 0)

    class Memory:
        calls = 0

        def read(self) -> dict[str, Any]:
            self.calls += 1
            if failed == "memory" and self.calls > 1:
                raise OSError("Memory disappeared")
            return snapshot()

    scope = monitor["main"].__globals__
    scope["Accounting"], scope["MemoryAccounting"] = CPU, Memory
    scope["render_memory"] = lambda _, **kwargs: False
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BUILDKITE_JOB_ID", raising=False)
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", "raise SystemExit(9)"])
    assert monitor["main"]() == 9
    output = next((tmp_path / "cpu-metrics/local").iterdir())
    result = json.loads((output / "summary.json").read_text())["memory"]
    if failed == "memory":
        assert result["last_usage_bytes"] is None and result["events"]["oom"] is None
        assert result["errors"] == ["Memory disappeared"]
        assert len((output / "cpu.csv").read_text().splitlines()) >= 2
    else:
        assert result["last_usage_bytes"] == 64 and result["errors"] == []


def test_render_failure_does_not_disable_memory_publication(monitor: dict[str, Any]) -> None:
    calls: list[Any] = []

    def fail(_: Any, **kwargs: Any) -> NoReturn:
        raise RuntimeError("CPU render failed")

    scope = monitor["render_and_publish"].__globals__
    scope["render"] = fail
    scope["render_memory"] = lambda _, **kwargs: True
    scope["publish"] = lambda *args, **kwargs: calls.append(args)
    monitor["render_and_publish"](Path("output"), 60)
    assert calls == [(Path("output"), 60, "memory")]


@pytest.mark.parametrize("phase", [None, "upload", "annotate"])
def test_memory_publication_context_and_failure_cleanup(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch, phase: str | None
) -> None:
    (tmp_path / "memory.png").write_bytes(b"png")
    calls: list[Any] = []

    def run(args: list[str], **kwargs: Any) -> None:
        calls.append((args, kwargs))
        if (phase == "upload" and args[1] == "artifact") or (
            phase == "annotate" and args[1] == "annotate"
        ):
            raise subprocess.TimeoutExpired(args, 20)

    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    monkeypatch.setenv("BUILDKITE_LABEL", "<label>")
    monkeypatch.setattr(subprocess, "run", run)
    monitor["publish"](tmp_path, 60, "memory")
    assert calls[0][0][-1].endswith("memory-60.png")
    if phase != "upload":
        assert "memory-job" in calls[1][0]
        assert "RAM usage: &lt;label&gt;" in calls[1][1]["input"]
    assert not (tmp_path / "memory-60.png").exists()
    assert (tmp_path / "memory.png").exists()


def test_memory_plotting_failure_still_saves_summary(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    write_memory(tmp_path, [snapshot()])
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ModuleNotFoundError):
        monitor["render_memory"](tmp_path)
    assert json.loads((tmp_path / "summary.json").read_text())["memory"]["sampled_peak_bytes"] == 64


@pytest.mark.parametrize("events", [False, True])
def test_memory_png_in_isolated_environment(tmp_path: Path, events: bool) -> None:
    interpreter = Path("/opt/vllm-gr-cpu-monitor/bin/python")
    if not interpreter.is_file():
        pytest.importorskip("matplotlib")
        interpreter = Path(sys.executable)
    values = (
        snapshot()
        if events
        else snapshot(
            oom_total=None,
            oom_kill_total=None,
            limit_hits_total=None,
            kernel_peak_bytes=None,
            limit_bytes=None,
            limit_state="unlimited",
        )
    )
    write_memory(tmp_path, [values, {**values, "usage_bytes": 128}])
    code = (
        "import runpy; from pathlib import Path; "
        f"assert runpy.run_path({str(SCRIPT)!r})['render_memory'](Path({str(tmp_path)!r}))"
    )
    subprocess.run([str(interpreter), "-I", "-c", code], check=True, timeout=30)
    assert (tmp_path / "memory.png").read_bytes().startswith(b"\x89PNG")
    result = json.loads((tmp_path / "summary.json").read_text())["memory"]
    assert result["sampled_peak_bytes"] == 128
    assert result["events"]["oom"] == (0 if events else None)


def test_memory_chart_keeps_oom_kills_visible_beside_limit_hits(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    write_memory(
        tmp_path,
        [
            snapshot(
                oom_total=int(index >= 40),
                oom_kill_total=int(index >= 40),
                oom_group_kill_total=0,
                limit_hits_total=5000 if index >= 40 else 0,
            )
            for index in range(70)
        ],
    )
    figures: list[Any] = []
    original = Figure.savefig

    def capture(figure: Any, *args: Any, **kwargs: Any) -> Any:
        figures.append(figure)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    assert monitor["render_memory"](tmp_path) is True
    figure = figures[-1]
    titles = " ".join(axis.get_title() for axis in figure.axes)
    assert "OOM-killed processes: 1" in titles
    lines = {line.get_label(): line for axis in figure.axes for line in axis.get_lines()}
    killed = lines["OOM-killed processes"]
    values = [int(value) for value in killed.get_ydata()]
    assert max(values) == 1 and values.index(1) == 40
    assert killed.axes.get_ylim()[1] == 1
    hits = lines["Limit hits (right axis)"]
    assert max(hits.get_ydata()) == 5000
    assert hits.axes is not killed.axes


def test_v1_chart_distinguishes_oom_kills_from_limit_hits(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure

    # cgroup v1 exposes only `oom_kill` and `memory.failcnt` (limit hits).
    write_memory(
        tmp_path,
        [
            snapshot(
                cgroup_version=1,
                oom_total=None,
                oom_group_kill_total=None,
                oom_kill_total=int(index >= 20),
                limit_hits_total=5000 if index >= 45 else 0,
            )
            for index in range(70)
        ],
    )
    figures: list[Any] = []
    original = Figure.savefig

    def capture(figure: Any, *args: Any, **kwargs: Any) -> Any:
        figures.append(figure)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    assert monitor["render_memory"](tmp_path) is True
    figure = figures[-1]
    lines = {line.get_label(): line for axis in figure.axes for line in axis.get_lines()}
    killed, hits = lines["OOM-killed processes"], lines["Limit hits (right axis)"]
    assert [int(value) for value in killed.get_ydata()].index(1) == 20
    assert [int(value) for value in hits.get_ydata()].index(5000) == 45
    assert "OOM events" not in lines and "Group OOM kills" not in lines
    # Distinguishable at a glance: different colors and line styles.
    assert to_rgba(killed.get_color()) != to_rgba(hits.get_color())
    assert killed.get_linestyle() != hits.get_linestyle()
    # A single combined legend on the event panel, so neither label can cover the other.
    panel = {killed.axes, hits.axes}
    legends = [axis.get_legend() for axis in panel if axis.get_legend() is not None]
    assert len(legends) == 1
    labels = [text.get_text() for text in legends[0].get_texts()]
    assert labels == ["OOM-killed processes", "Limit hits (right axis)"]
    assert all(text.get_visible() for text in legends[0].get_texts())


def test_closed_stderr_warning_preserves_launch_count_and_exit_code(tmp_path: Path) -> None:
    runner = tmp_path / "runner.py"
    runner.write_text(
        "import os, runpy, sys\n"
        f"monitor = runpy.run_path({str(SCRIPT)!r})\n"
        "scope = monitor['main'].__globals__\n"
        "class CPU:\n"
        "    def read(self):\n"
        "        return (1, 1, 0, 0)\n"
        "def unavailable():\n"
        "    raise OSError('missing RAM controller')\n"
        "scope['Accounting'] = CPU\n"
        "scope['MemoryAccounting'] = unavailable\n"
        "scope['render'] = scope['render_memory'] = lambda *a, **k: False\n"
        "read_end, write_end = os.pipe()\n"
        "os.close(read_end)\n"
        "sys.stderr = os.fdopen(write_end, 'w')\n"
        "command = (\"from pathlib import Path; p=Path('launched'); \"\n"
        "           \"p.write_text(p.read_text()+'x' if p.exists() else 'x'); \"\n"
        '           "raise SystemExit(7)")\n'
        "sys.argv = ['monitor', '--', sys.executable, '-c', command]\n"
        "raise SystemExit(monitor['main']())\n"
    )
    result = subprocess.run(
        [sys.executable, str(runner)],
        cwd=tmp_path,
        env=subprocess_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 7, (result.returncode, result.stdout[-2000:])
    assert (tmp_path / "launched").read_text() == "x"


def write_stub_monitor(path: Path) -> Path:
    """A current monitor (with the scoped-upload marker) using controlled counters.

    ``BASELINE_DELAY`` makes the first CPU read create ``baseline`` and then
    pause, so a test can cancel the job while the monitor is still starting.
    """
    path.write_text(
        "INVOCATION_SCOPED_UPLOADS = True\n"
        "import os, runpy, sys, time\n"
        "from pathlib import Path\n"
        f"monitor = runpy.run_path({str(SCRIPT)!r})\n"
        "scope = monitor['main'].__globals__\n"
        "class CPU:\n"
        "    reads = 0\n"
        "    def read(self):\n"
        "        CPU.reads += 1\n"
        "        if CPU.reads == 1 and os.environ.get('BASELINE_DELAY'):\n"
        "            Path('baseline').write_text('reading')\n"
        "            time.sleep(float(os.environ['BASELINE_DELAY']))\n"
        "        return (1, 1, 0, 0)\n"
        "class Memory:\n"
        "    def read(self):\n"
        f"        return {snapshot()!r}\n"
        "scope['Accounting'] = CPU\n"
        "scope['MemoryAccounting'] = Memory\n"
        "scope['render'] = scope['render_memory'] = lambda *a, **k: False\n"
        "raise SystemExit(monitor['main']())\n"
    )
    return path


def write_legacy_monitor(path: Path) -> Path:
    """An older monitor: no scoped-upload marker and no uploads of its own."""
    path.write_text("raise SystemExit(7)\n")
    return path


def wrapper_script(command: str, monitor_script: Path, **kwargs: Any) -> str:
    """Render the pipeline wrapper as the job shell runs it, with local paths."""
    uploader = runpy.run_path(str(SCRIPT.with_name("upload_pipeline.py")))
    wrapped = uploader["_monitor_cpu_command"](command, **kwargs)
    assert isinstance(wrapped, str)
    return (
        wrapped.replace(uploader["MONITOR_PYTHON"], shlex.quote(sys.executable))
        .replace(uploader["MONITOR_SCRIPT"], shlex.quote(str(monitor_script)))
        # Simulate Buildkite's upload-time interpolation of `$$`.
        .replace("$$", "$")
    )


def install_agent_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job: str) -> Path:
    """Record agent calls; ``AGENT_STALL`` stalls uploads of legacy fixed-name files."""
    event_log = tmp_path / "events.log"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    agent = bindir / "buildkite-agent"
    agent.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$*" >> "$EVENT_LOG"\n'
        'case "$3" in\n'
        "  cpu-metrics/*/run-*) ;;\n"
        '  cpu-metrics/*) [ -z "$AGENT_STALL" ] || exec sleep "$AGENT_STALL" ;;\n'
        "esac\n"
    )
    agent.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", job)
    monkeypatch.setenv("EVENT_LOG", str(event_log))
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ.get("PATH", ""))
    return event_log


def run_diagnosed(
    script: str,
    monkeypatch: pytest.MonkeyPatch,
    ready: Any = None,
    signum: int = signal.SIGTERM,
) -> int:
    """Run the wrapper under job_diagnostics, signalling its group once ``ready()``."""
    from tools.ci import job_diagnostics

    original_popen = subprocess.Popen
    launched: dict[str, Any] = {}

    def recording_popen(args: Any, **kwargs: Any) -> Any:
        child = original_popen(args, **kwargs)
        if Path(args[0]).name == "bash":
            launched["proc"] = child
        return child

    monkeypatch.setattr(job_diagnostics.subprocess, "Popen", recording_popen)
    sender = None
    if ready is not None:

        def send() -> None:
            while "proc" not in launched or not ready():
                time.sleep(0.01)
            os.killpg(launched["proc"].pid, signum)

        sender = threading.Thread(target=send, daemon=True)
        sender.start()
    status = job_diagnostics.run_command(script)
    assert isinstance(status, int)
    if sender is not None:
        sender.join(timeout=10)
        assert not sender.is_alive()
    return status


@pytest.mark.parametrize("shell", ["/bin/bash -e -c", "/bin/sh -e -c"])
def test_sigterm_waits_for_monitor_cleanup_before_job_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell: str
) -> None:
    child_code = (
        "import os, signal, time\n"
        "from pathlib import Path\n"
        "def stop(signum, frame):\n"
        "    time.sleep(0.7)\n"
        "    with open(os.environ['EVENT_LOG'], 'a') as stream:\n"
        "        stream.write('cleanup\\n')\n"
        "    raise SystemExit(7)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "Path('ready').write_text('ready')\n"
        "while True:\n"
        "    time.sleep(0.02)\n"
    )
    # `exec` lets the Python process own the exit status, independent of how
    # the host's `BUILDKITE_SHELL` (for example Dash) reacts to TERM itself.
    command = f"exec {shlex.quote(sys.executable)} -c {shlex.quote(child_code)}"
    script = wrapper_script(command, write_stub_monitor(tmp_path / "stub_monitor.py"))
    event_log = install_agent_stub(tmp_path, monkeypatch, "signal-job")
    monkeypatch.setenv("BUILDKITE_SHELL", shell)
    status = run_diagnosed(script, monkeypatch, ready=(tmp_path / "ready").exists)
    assert status == 7

    lines = event_log.read_text().splitlines()
    cleanup_index = lines.index("cleanup")
    finished_index = next(
        index
        for index, line in enumerate(lines)
        if line.endswith("ci-diagnostics/signal-job/finished.json")
    )
    csv_uploads = [index for index, line in enumerate(lines) if line.endswith("cpu.csv")]
    assert cleanup_index < finished_index
    assert csv_uploads and all(index < finished_index for index in csv_uploads)
    finished = json.loads((tmp_path / "ci-diagnostics/signal-job/finished.json").read_text())
    assert finished["exit_status"] == 7


@pytest.mark.parametrize("signum,expected", [(signal.SIGTERM, 143), (signal.SIGINT, 130)])
def test_cancellation_during_baseline_read_never_launches_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: int, expected: int
) -> None:
    command = f"{shlex.quote(sys.executable)} -c " + shlex.quote(
        "from pathlib import Path; Path('launched').write_text('x'); raise SystemExit(7)"
    )
    script = wrapper_script(command, write_stub_monitor(tmp_path / "stub_monitor.py"))
    install_agent_stub(tmp_path, monkeypatch, "cancel-job")
    monkeypatch.setenv("BASELINE_DELAY", "1.5")
    status = run_diagnosed(script, monkeypatch, ready=(tmp_path / "baseline").exists, signum=signum)
    assert status == expected
    assert not (tmp_path / "launched").exists()
    finished = json.loads((tmp_path / "ci-diagnostics/cancel-job/finished.json").read_text())
    assert finished["exit_status"] == expected


@pytest.mark.parametrize("signum,expected", [(signal.SIGTERM, 143), (signal.SIGINT, 130)])
def test_cancellation_during_marker_check_never_launches_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: int, expected: int
) -> None:
    command = f"{shlex.quote(sys.executable)} -c " + shlex.quote(
        "from pathlib import Path; Path('launched').write_text('x'); raise SystemExit(7)"
    )
    script = wrapper_script(command, write_stub_monitor(tmp_path / "stub_monitor.py"))
    install_agent_stub(tmp_path, monkeypatch, "cancel-check-job")
    grep_shim = tmp_path / "bin" / "grep"
    grep_shim.write_text("#!/bin/sh\nprintf checking > checking\nexec sleep 5\n")
    grep_shim.chmod(0o755)
    status = run_diagnosed(script, monkeypatch, ready=(tmp_path / "checking").exists, signum=signum)
    assert status == expected
    assert not (tmp_path / "launched").exists()
    finished = json.loads((tmp_path / "ci-diagnostics/cancel-check-job/finished.json").read_text())
    assert finished["exit_status"] == expected


def test_marker_check_error_skips_legacy_fallback_and_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = "grep-error-job"
    legacy = tmp_path / "cpu-metrics" / job
    legacy.mkdir(parents=True)
    fixed = [f"cpu-metrics/{job}/{name}" for name in ("cpu.csv", "cpu.png", "summary.json")]
    for name in ("cpu.csv", "cpu.png", "summary.json"):
        (legacy / name).write_text("stale")
    script = wrapper_script("exit 7", write_stub_monitor(tmp_path / "stub_monitor.py"))
    event_log = install_agent_stub(tmp_path, monkeypatch, job)
    grep_shim = tmp_path / "bin" / "grep"
    grep_shim.write_text("#!/bin/sh\nexit 2\n")
    grep_shim.chmod(0o755)
    monkeypatch.delenv("BUILDKITE_SHELL", raising=False)
    result = subprocess.run(
        ["/bin/bash", "-e", "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 7, (result.returncode, result.stderr[-2000:])
    assert "skipping legacy upload fallback" in result.stderr
    uploaded = [
        line.split()[-1]
        for line in event_log.read_text().splitlines()
        if line.startswith("artifact upload ")
    ]
    assert uploaded and not set(uploaded) & set(fixed)
    assert all(Path(path).parent.name.startswith("run-") for path in uploaded)
    assert {Path(path).name for path in uploaded} >= {"cpu.csv", "memory.csv"}


@pytest.mark.parametrize("cancel", [False, True])
def test_stalled_legacy_upload_is_bounded_and_keeps_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    job = "stalled-job"
    legacy = tmp_path / "cpu-metrics" / job
    legacy.mkdir(parents=True)
    for name in ("cpu.csv", "cpu.png", "summary.json"):
        (legacy / name).write_text("legacy")
    budget = 2.0
    script = wrapper_script(
        "exit 7", write_legacy_monitor(tmp_path / "legacy_monitor.py"), legacy_upload_budget=budget
    )
    event_log = install_agent_stub(tmp_path, monkeypatch, job)
    monkeypatch.setenv("AGENT_STALL", "60")

    def uploading() -> bool:
        return event_log.is_file() and f"cpu-metrics/{job}/cpu.csv" in event_log.read_text()

    started = time.monotonic()
    status = run_diagnosed(script, monkeypatch, ready=uploading if cancel else None)
    elapsed = time.monotonic() - started
    assert status == 7
    # Bounded by the shared budget (plus process startup), never by the 60 s stall.
    assert elapsed < budget + 10, elapsed
    if not cancel:
        assert elapsed >= budget
    finished = json.loads((tmp_path / f"ci-diagnostics/{job}/finished.json").read_text())
    assert finished["exit_status"] == 7
    legacy_uploads = [
        line for line in event_log.read_text().splitlines() if f"cpu-metrics/{job}/" in line
    ]
    # The stalled first upload exhausted the shared budget; nothing else was tried.
    assert legacy_uploads == [f"artifact upload cpu-metrics/{job}/cpu.csv"]


@pytest.mark.parametrize("checkout", ["legacy", "current"])
def test_legacy_fallback_uploads_fixed_names_only_for_legacy_monitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checkout: str
) -> None:
    job = "current-job"
    for attempt in (job, "other-job"):
        directory = tmp_path / "cpu-metrics" / attempt
        directory.mkdir(parents=True)
        for name in ("cpu.csv", "cpu.png", "summary.json"):
            (directory / name).write_text("stale")
    monitor_script = (
        write_legacy_monitor(tmp_path / "legacy_monitor.py")
        if checkout == "legacy"
        else write_stub_monitor(tmp_path / "stub_monitor.py")
    )
    script = wrapper_script("exit 7", monitor_script)
    event_log = install_agent_stub(tmp_path, monkeypatch, job)
    monkeypatch.delenv("BUILDKITE_SHELL", raising=False)
    result = subprocess.run(
        ["/bin/bash", "-e", "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 7, (result.returncode, result.stderr[-2000:])
    uploaded = [
        line.split()[-1]
        for line in event_log.read_text().splitlines()
        if line.startswith("artifact upload ")
    ]
    assert not any("other-job" in path for path in uploaded)
    fixed = [f"cpu-metrics/{job}/{name}" for name in ("cpu.csv", "cpu.png", "summary.json")]
    if checkout == "legacy":
        assert uploaded == fixed
    else:
        # Only this invocation's own results; stale fixed-name files are skipped.
        assert uploaded and not set(uploaded) & set(fixed)
        assert all(Path(path).parent.name.startswith("run-") for path in uploaded)
        assert {Path(path).name for path in uploaded} >= {"cpu.csv", "memory.csv"}


def test_signal_forwarding_with_memory_active(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable() -> NoReturn:
        raise OSError("no CPU accounting")

    class Memory:
        def read(self) -> dict[str, Any]:
            return snapshot()

    class Child:
        pid = 1234

        def wait(self) -> int:
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(handler)
            handler(signal.SIGTERM, None)
            return -signal.SIGTERM

    sent: list[Any] = []
    scope = monitor["main"].__globals__
    scope["Accounting"], scope["MemoryAccounting"] = unavailable, Memory
    scope["render_memory"] = lambda _, **kwargs: False
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: Child())
    monkeypatch.setattr(os, "killpg", lambda *args: sent.append(args), raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BUILDKITE_JOB_ID", raising=False)
    monkeypatch.setattr(sys, "argv", ["monitor", "--", "unused"])
    before = signal.getsignal(signal.SIGTERM)
    assert monitor["main"]() == 143
    assert sent == [(1234, signal.SIGTERM)]
    assert signal.getsignal(signal.SIGTERM) == before


def test_bad_cpu_csv_does_not_discard_memory_summary(
    tmp_path: Path, monitor: dict[str, Any]
) -> None:
    (tmp_path / "cpu.csv").write_text("interval_seconds,cores,partial\nwrong,2,0\n")
    write_memory(tmp_path, [snapshot()])
    assert monitor["summarize"](tmp_path) == []
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["memory"]["last_usage_bytes"] == 64
    assert "average_cores" not in result


def test_bad_memory_csv_does_not_discard_cpu_summary(
    tmp_path: Path, monitor: dict[str, Any]
) -> None:
    (tmp_path / "cpu.csv").write_text("interval_seconds,cores,partial\n1,2,0\n")
    (tmp_path / "memory.csv").write_text("usage_bytes\ninvalid\n")
    monitor["summarize"](tmp_path)
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["average_cores"] == 2 and "memory" not in result


def test_mount_escape_order_preserves_literal_escape(monitor: dict[str, Any]) -> None:
    assert monitor["unescape_mount"](r"/a\040b\011c\012d\134040") == "/a b\tc\nd\\040"


@pytest.mark.parametrize("available", [False, True])
def test_group_oom_counter_is_optional_and_separate(
    tmp_path: Path, monitor: dict[str, Any], available: bool
) -> None:
    proc, leaf = tree(tmp_path, 2)
    (leaf / "memory.events").write_text(
        "oom 6\noom_kill 4\n" + ("oom_group_kill 2\n" if available else "")
    )
    result = monitor["MemoryAccounting"](proc).read()
    assert result["oom_total"] == 6 and result["oom_kill_total"] == 4
    assert result["oom_group_kill_total"] == (2 if available else None)


@pytest.mark.parametrize("blocked", ["sample_memory", "snapshots"])
def test_unfinished_thread_skips_final_render_without_changing_exit(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    blocked: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unavailable() -> NoReturn:
        raise OSError("no CPU accounting")

    class Memory:
        def read(self) -> dict[str, Any]:
            return snapshot()

    class Thread:
        def __init__(self, target: Any, **kwargs: Any) -> None:
            self.target = target

        def start(self) -> None:
            pass

        def join(self, timeout: int) -> None:
            assert timeout in (5, 50)

        def is_alive(self) -> bool:
            return bool(self.target.__name__ == blocked)

    scope = monitor["main"].__globals__
    scope["Accounting"], scope["MemoryAccounting"] = unavailable, Memory
    monkeypatch.setattr(scope["threading"], "Thread", Thread)
    monkeypatch.setattr(
        subprocess, "Popen", lambda *args, **kwargs: type("Child", (), {"wait": lambda self: 7})()
    )
    calls: list[Any] = []
    scope["render_and_publish"] = lambda *args, **kwargs: calls.append(args)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["monitor", "--", "unused"])
    assert monitor["main"]() == 7 and calls == []
    assert "skipping final render" in capsys.readouterr().err


@pytest.mark.parametrize("target", ["sample", "sample_memory", "snapshots"])
@pytest.mark.parametrize("phase", ["create", "start"])
def test_worker_startup_failure_preserves_child_and_other_sampler(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    phase: str,
) -> None:
    scope = monitor["main"].__globals__
    real_thread = scope["threading"].Thread

    class CPU:
        def read(self) -> tuple[int, int, int, int]:
            return (1, 1, 0, 0)

    class Memory:
        def read(self) -> dict[str, Any]:
            return snapshot()

    def thread_factory(*, target: Any, **kwargs: Any) -> Any:
        if target.__name__ == failed:
            if phase == "create":
                raise RuntimeError("thread construction failed")

            class Failed:
                def start(self) -> None:
                    raise RuntimeError("can't start new thread")

                def join(self, **kwargs: Any) -> None:
                    pytest.fail("attempted to join an unstarted thread")

            return Failed()
        return real_thread(target=target, **kwargs)

    failed = target
    scope["Accounting"], scope["MemoryAccounting"] = CPU, Memory
    scope["render"] = lambda output, **kwargs: bool(scope["summarize"](output)) and False
    scope["render_memory"] = lambda _, **kwargs: False
    monkeypatch.setattr(scope["threading"], "Thread", thread_factory)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BUILDKITE_JOB_ID", raising=False)
    code = "from pathlib import Path; p=Path('launched'); p.write_text(p.read_text()+'x' if p.exists() else 'x'); raise SystemExit(7)"
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", code])
    assert monitor["main"]() == 7
    assert (tmp_path / "launched").read_text() == "x"
    output = next((tmp_path / "cpu-metrics/local").iterdir())
    if target != "sample":
        assert list(csv.DictReader((output / "cpu.csv").open()))
    if target != "sample_memory":
        assert list(csv.DictReader((output / "memory.csv").open()))


def test_transient_memory_read_recovers_and_captures_later_peak(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Memory:
        calls = 0

        def read(self) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 2:
                raise OSError("transient read failure")
            return snapshot(usage_bytes=64 if self.calls == 1 else 1024)

    def unavailable() -> NoReturn:
        raise OSError("no CPU")

    scope = monitor["main"].__globals__
    scope["Accounting"], scope["MemoryAccounting"] = unavailable, Memory
    scope["render_memory"] = lambda _, **kwargs: False
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BUILDKITE_JOB_ID", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["monitor", "--", sys.executable, "-c", "import time; time.sleep(2.2)"]
    )
    assert monitor["main"]() == 0
    output = next((tmp_path / "cpu-metrics/local").iterdir())
    rows = list(csv.DictReader((output / "memory.csv").open()))
    assert rows[1]["error"] == "transient read failure"
    assert rows[1]["partial"] == "0"
    result = json.loads((output / "summary.json").read_text())["memory"]
    assert result["sampled_peak_bytes"] == 1024
    assert all(value is None for value in result["events"].values())


def test_memory_sampling_follows_one_second_deadlines(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Memory:
        def read(self) -> dict[str, Any]:
            time.sleep(0.3)
            return snapshot()

    def unavailable() -> NoReturn:
        raise OSError("no CPU")

    scope = monitor["main"].__globals__
    scope["Accounting"], scope["MemoryAccounting"] = unavailable, Memory
    scope["render"] = scope["render_memory"] = lambda *args, **kwargs: False
    original_open = Path.open

    def delayed_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.name == "memory.csv" and args[:1] == ("w",):
            time.sleep(0.65)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", delayed_open)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BUILDKITE_JOB_ID", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["monitor", "--", sys.executable, "-c", "import time; time.sleep(4.75)"]
    )
    assert monitor["main"]() == 0
    output = next((tmp_path / "cpu-metrics/local").iterdir())
    rows = list(csv.DictReader((output / "memory.csv").open()))
    assert len(rows) >= 6
    assert rows[0]["partial"] == "0"
    assert rows[-1]["partial"] == "1"
    assert all(row["partial"] == "0" for row in rows[1:-1])
    periodic = [float(row["elapsed_seconds"]) for row in rows[1:-1]]
    assert len(periodic) >= 4
    for expected, observed in enumerate(periodic, start=1):
        assert abs(observed - expected) < 0.25, periodic
    initial_timestamp = float(rows[0]["timestamp"])
    for row in rows:
        assert (
            abs(float(row["timestamp"]) - initial_timestamp - float(row["elapsed_seconds"])) < 0.2
        )


def test_reused_directory_does_not_report_or_publish_previous_ram(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CPU:
        def read(self) -> tuple[int, int, int, int]:
            return (1, 1, 0, 0)

    class Memory:
        calls = 0

        def read(self) -> dict[str, Any]:
            self.calls += 1
            return snapshot(oom_kill_total=self.calls)

    def unavailable() -> NoReturn:
        raise OSError("RAM disabled")

    scope = monitor["main"].__globals__
    scope["Accounting"], scope["MemoryAccounting"] = CPU, Memory
    published: list[str] = []
    scope["render"] = lambda output, **kwargs: bool(scope["summarize"](output))
    outputs: list[Path] = []

    def render_memory(output: Path, **kwargs: Any) -> bool:
        outputs.append(output)
        return bool(scope["csv_rows"](output, "memory.csv"))

    scope["render_memory"] = render_memory
    scope["publish"] = lambda output, snap, metric="cpu", **kwargs: published.append(metric)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BUILDKITE_JOB_ID", raising=False)
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", "pass"])
    assert monitor["main"]() == 0
    output = next((tmp_path / "cpu-metrics/local").iterdir())
    assert json.loads((output / "summary.json").read_text())["memory"]["events"]["oom_kill"] == 1
    (output / "memory.png").write_bytes(b"old chart")
    (output / "memory-60.png").write_bytes(b"old snapshot")
    published.clear()
    scope["MemoryAccounting"] = unavailable
    assert monitor["main"]() == 0
    current = outputs[-1]
    assert current != output
    summary = json.loads((current / "summary.json").read_text())
    assert "average_cores" in summary and "memory" not in summary
    assert published == ["cpu"]
    assert not list(current.glob("memory*"))
    assert (output / "memory.png").read_bytes() == b"old chart"


@pytest.mark.parametrize("duration,expected_wait", [(60, 0), (15, 45), (135, 45)])
def test_refresh_deadlines_include_publication_time(
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    duration: int,
    expected_wait: int,
) -> None:
    now = 0.0
    waits: list[float] = []
    scope = monitor["refresh_snapshots"].__globals__

    class Stop:
        def wait(self, delay: float) -> bool:
            nonlocal now
            waits.append(delay)
            now += delay
            return len(waits) == 2

    def publish(*args: Any) -> None:
        nonlocal now
        now += duration

    monkeypatch.setattr(scope["time"], "monotonic", lambda: now)
    scope["render_and_publish"] = publish
    monitor["refresh_snapshots"](Path("unused"), Stop())
    assert waits == [60, expected_wait]


def test_slow_agent_calls_share_bounded_cycle_budget(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = monitor["render_and_publish"].__globals__
    now = 0.0
    timeouts: list[float] = []

    def run(args: list[str], **kwargs: Any) -> None:
        nonlocal now
        timeout = kwargs["timeout"]
        timeouts.append(timeout)
        now += min(timeout, 15)
        if timeout < 15:
            raise subprocess.TimeoutExpired(args, timeout)

    for metric in ("cpu", "memory"):
        (tmp_path / f"{metric}.png").write_bytes(b"chart")
    scope["render"] = scope["render_memory"] = lambda _, **kwargs: True
    monkeypatch.setattr(scope["time"], "monotonic", lambda: now)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    monitor["render_and_publish"](tmp_path, 60)
    assert now == 40
    assert timeouts == [20, 20, 10]
    assert not list(tmp_path.glob("*-60.png"))


def test_busy_memory_csv_does_not_block_periodic_cpu_publication(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "cpu.csv").write_text("interval_seconds,cores,partial\n1,2,0\n")
    write_memory(tmp_path, [snapshot()])
    scope = monitor["render_and_publish"].__globals__
    published: list[str] = []
    blocked_phase = [True]
    scope["render"] = lambda output, **kwargs: bool(kwargs.get("rows")) and bool(
        (output / "cpu.png").write_bytes(b"chart") or True
    )
    scope["render_memory"] = lambda output, **kwargs: bool(kwargs.get("rows")) and bool(
        (output / "memory.png").write_bytes(b"chart") or True
    )

    def publish(output: Path, snapshot: int, metric: str = "cpu", **kwargs: Any) -> None:
        if blocked_phase[0]:
            assert not release.is_set(), "CPU chart waited for the blocked memory writer"
        published.append(metric)

    scope["publish"] = publish
    release = threading.Event()
    holder_started = threading.Event()

    def hold_memory_lock() -> None:
        with scope["CSV_LOCKS"]["memory.csv"]:
            holder_started.set()
            release.wait(5)

    holder = threading.Thread(target=hold_memory_lock, daemon=True)
    holder.start()
    assert holder_started.wait(2)
    try:
        started = time.monotonic()
        monitor["render_and_publish"](tmp_path, 60, deadline=started + 1.5)
        elapsed = time.monotonic() - started
        assert "cpu" in published and "memory" not in published
        assert elapsed < 1.5, f"periodic publication exceeded its budget: {elapsed}"
    finally:
        release.set()
        holder.join(2)
    assert not holder.is_alive()
    blocked_phase[0] = False
    published.clear()
    monitor["render_and_publish"](tmp_path, 61)
    assert published == ["cpu", "memory"]


@pytest.mark.parametrize("failure", ["none", "list", "unlink"])
def test_invocation_artifacts_exclude_old_data_without_cleanup(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    # Seed legacy output plus an earlier isolated invocation. Neither may be changed.
    parent = tmp_path / "cpu-metrics/local"
    parent.mkdir(parents=True)
    previous = parent / "run-previous"
    previous.mkdir()
    for directory in (parent, previous):
        write_memory(directory, [snapshot(), snapshot(oom_kill_total=3)])
        (directory / "memory.png").write_bytes(b"old RAM")
        (directory / "summary.json").write_text('{"memory":{"events":{"oom_kill":1}}}')
    unrelated = {"memory-baseline.csv": b"baseline", "cpu-profile.png": b"profile"}
    for name, content in unrelated.items():
        (parent / name).write_bytes(content)

    class CPU:
        def read(self) -> tuple[int, int, int, int]:
            return (1, 1, 0, 0)

    def unavailable() -> NoReturn:
        raise OSError("RAM unavailable")

    scope = monitor["main"].__globals__
    scope["Accounting"], scope["MemoryAccounting"] = CPU, unavailable
    outputs: list[Path] = []

    def render(output: Path, **kwargs: Any) -> bool:
        outputs.append(output)
        scope["summarize"](output)
        (output / "cpu.png").write_bytes(b"current CPU")
        return True

    scope["render"] = render
    # Exercise the real RAM renderer: it must see no rows and never import plotting.
    uploaded: list[Path] = []
    annotations: list[str] = []

    def agent(args: list[str], **kwargs: Any) -> None:
        if args[1] == "artifact":
            path = Path(args[-1])
            assert path.is_file()
            uploaded.append(path)
        else:
            annotations.append(kwargs["input"])

    original_scandir, original_unlink = os.scandir, Path.unlink

    def scandir(path: Any) -> Any:
        if failure == "list" and Path(path).resolve() == parent:
            raise PermissionError("directory listing denied")
        return original_scandir(path)

    def unlink(path: Path, *args: Any, **kwargs: Any) -> None:
        if failure == "unlink" and path == parent / "memory.csv":
            raise PermissionError("old RAM CSV cannot be removed")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(subprocess, "run", agent)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "local")
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", "raise SystemExit(7)"])
    assert monitor["main"]() == 7
    current = outputs[-1]
    for name, content in unrelated.items():
        assert (parent / name).read_bytes() == content
    summary = json.loads((current / "summary.json").read_text())
    assert "average_cores" in summary and "memory" not in summary
    assert current.parent == Path("cpu-metrics/local") and current.name.startswith("run-")
    assert current.resolve() not in (parent, previous)
    assert all(path.parent == current for path in uploaded)
    assert {path.name for path in uploaded} == {
        "cpu-final.png",
        "cpu.png",
        "cpu.csv",
        "summary.json",
    }
    assert all("RAM usage" not in body for body in annotations)
    for name, content in unrelated.items():
        assert (parent / name).read_bytes() == content
    for directory in (parent, previous):
        assert (directory / "memory.png").read_bytes() == b"old RAM"
        assert (
            json.loads((directory / "summary.json").read_text())["memory"]["events"]["oom_kill"]
            == 1
        )
    uploader = runpy.run_path(str(SCRIPT.with_name("upload_pipeline.py")))
    step: dict[str, Any] = {"command": "exit 7", "artifact_paths": ["results/*.json"]}
    uploader["_monitor_cpu"](step)
    assert step["artifact_paths"] == ["results/*.json"]


@pytest.mark.parametrize("failure", ["none", "timeout", "error"])
def test_final_artifact_upload_is_exact_bounded_and_nonfatal(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    for name in ("cpu.csv", "summary.json", "memory.csv", "memory-baseline.csv", "cpu-profile.png"):
        (tmp_path / name).write_bytes(b"result")
    now = 0.0
    calls: list[tuple[str, float]] = []
    scope = monitor["upload_results"].__globals__

    def agent(args: list[str], **kwargs: Any) -> None:
        nonlocal now
        timeout = kwargs["timeout"]
        calls.append((Path(args[-1]).name, timeout))
        if failure == "timeout":
            now += timeout
            raise subprocess.TimeoutExpired(args, timeout)
        if failure == "error":
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    monkeypatch.setattr(scope["time"], "monotonic", lambda: now)
    monkeypatch.setattr(subprocess, "run", agent)
    monitor["upload_results"](tmp_path)
    assert all(0 < timeout <= 20 for _, timeout in calls)
    if failure == "timeout":
        assert now == 40
        assert [name for name, _ in calls] == ["cpu.csv", "memory.csv"]
    else:
        assert [name for name, _ in calls] == ["cpu.csv", "memory.csv", "summary.json"]


@pytest.mark.parametrize("failure", ["directory", "upload"])
def test_output_setup_or_final_upload_failure_preserves_child(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    class CPU:
        def read(self) -> tuple[int, int, int, int]:
            return (1, 1, 0, 0)

    def unavailable() -> NoReturn:
        raise OSError("unavailable")

    scope = monitor["main"].__globals__
    scope["Accounting"], scope["MemoryAccounting"] = CPU, unavailable
    scope["render"] = lambda output, **kwargs: bool(scope["summarize"](output)) and False
    attempted: list[str] = []

    def agent(args: list[str], **kwargs: Any) -> NoReturn:
        attempted.append(Path(args[-1]).name)
        raise subprocess.CalledProcessError(1, args)

    if failure == "directory":
        monkeypatch.setattr(scope["tempfile"], "mkdtemp", lambda **kwargs: unavailable())
    monkeypatch.setattr(subprocess, "run", agent)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "local")
    code = "from pathlib import Path; Path('launched').write_text('once'); raise SystemExit(7)"
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", code])
    assert monitor["main"]() == 7
    assert (tmp_path / "launched").read_text() == "once"
    assert attempted == ([] if failure == "directory" else ["cpu.csv", "summary.json"])


@pytest.mark.parametrize("blocked", ["snapshots", "sample_memory", "sample"])
def test_shutdown_uploads_only_stopped_samplers_csvs(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    blocked: str,
) -> None:
    class CPU:
        def read(self) -> tuple[int, int, int, int]:
            return (1, 1, 0, 0)

    class Memory:
        def read(self) -> dict[str, Any]:
            return snapshot()

    class Thread:
        def __init__(self, target: Any, **kwargs: Any) -> None:
            self.target = target

        def start(self) -> None:
            pass

        def join(self, timeout: int) -> None:
            assert timeout in (5, 50)
            if self.target.__name__ not in (blocked, "snapshots"):
                self.target()

        def is_alive(self) -> bool:
            return bool(self.target.__name__ == blocked)

    scope = monitor["main"].__globals__
    scope["Accounting"], scope["MemoryAccounting"] = CPU, Memory
    scope["render_and_publish"] = lambda *args, **kwargs: pytest.fail("unsafe final render")
    monkeypatch.setattr(scope["threading"], "Thread", Thread)
    uploaded: dict[str, bytes] = {}

    def agent(args: list[str], **kwargs: Any) -> None:
        path = Path(args[-1])
        uploaded[path.name] = path.read_bytes()

    monkeypatch.setattr(subprocess, "run", agent)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", "raise SystemExit(7)"])
    assert monitor["main"]() == 7
    expected = {"cpu.csv", "memory.csv"}
    if blocked == "sample_memory":
        expected.remove("memory.csv")
    if blocked == "sample":
        expected.remove("cpu.csv")
    assert set(uploaded) == expected
    for content in uploaded.values():
        rows = list(csv.DictReader(content.decode().splitlines()))
        assert rows[-1]["partial"] == "1"


@pytest.mark.parametrize("truncated", [False, True])
def test_final_memory_write_failure_marks_window_incomplete(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    truncated: bool,
) -> None:
    class Memory:
        calls = 0

        def read(self) -> dict[str, Any]:
            self.calls += 1
            return snapshot(oom_kill_total=self.calls, usage_bytes=64 * self.calls)

    def unavailable() -> NoReturn:
        raise OSError("no CPU")

    original = csv.DictWriter.writerow

    def write(writer: Any, row: dict[str, Any]) -> Any:
        if row.get("partial") == 1:
            if truncated:
                writer.writer.writerow([row["timestamp"], ""])
            raise OSError("final RAM row lost")
        return original(writer, row)

    scope = monitor["main"].__globals__
    scope["Accounting"], scope["MemoryAccounting"] = unavailable, Memory
    scope["render"] = scope["render_memory"] = lambda *args, **kwargs: False
    captured: list[dict[str, Any]] = []

    def agent(args: list[str], **kwargs: Any) -> None:
        if Path(args[-1]).name == "summary.json":
            captured.append(json.loads(Path(args[-1]).read_text()))

    monkeypatch.setattr(csv.DictWriter, "writerow", write)
    monkeypatch.setattr(subprocess, "run", agent)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", "raise SystemExit(7)"])
    assert monitor["main"]() == 7
    memory = captured[0]["memory"]
    assert memory["window_complete"] is False
    assert all(value is None for value in memory["events"].values())
    assert memory["sampled_peak_bytes"] == 128
    assert "final RAM row lost" in memory["errors"]


def test_refresh_reads_each_csv_once_and_preserves_combined_summary(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "cpu.csv").write_text(
        "timestamp,elapsed_seconds,interval_seconds,cores,user_cores,system_cores,throttled_seconds,partial\n"
        "0,1,1,2,1,1,0,0\n"
    )
    write_memory(tmp_path, [snapshot(), snapshot(oom_kill_total=3)])
    scope = monitor["render_and_publish"].__globals__
    read = scope["csv_rows"]
    reads: dict[str, int] = {}

    def once(output: Path, name: str, timeout: float | None = None) -> Any:
        reads[name] = reads.get(name, 0) + 1
        if reads[name] > 1:
            raise OSError("duplicate CSV read")
        return read(output, name, timeout=timeout)

    scope["csv_rows"] = once
    uploaded: list[dict[str, Any]] = []

    def agent(args: list[str], **kwargs: Any) -> None:
        if Path(args[-1]).name == "summary.json":
            uploaded.append(json.loads(Path(args[-1]).read_text()))

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    monkeypatch.setattr(subprocess, "run", agent)
    monitor["render_and_publish"](tmp_path, 60)
    monitor["upload_results"](tmp_path)
    assert reads == {"cpu.csv": 1, "memory.csv": 1}
    summary = uploaded[0]
    assert summary["average_cores"] == summary["peak_cores"] == summary["p95_cores"] == 2
    assert summary["memory"]["events"]["oom_kill"] == 1
    assert "window_complete" not in summary["memory"]  # periodic deltas remain usable


@pytest.mark.parametrize("delay,expected", [(10, 4), (15, 3)])
def test_upload_budget_prioritizes_both_csvs_then_json(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    delay: int,
    expected: int,
) -> None:
    names = ["cpu.csv", "memory.csv", "summary.json", "cpu.png", "memory.png"]
    for name in names:
        (tmp_path / name).write_bytes(b"result")
    now = 0.0
    calls: list[str] = []
    scope = monitor["upload_results"].__globals__

    def agent(args: list[str], **kwargs: Any) -> None:
        nonlocal now
        calls.append(Path(args[-1]).name)
        now += min(delay, kwargs["timeout"])
        if kwargs["timeout"] < delay:
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(scope["time"], "monotonic", lambda: now)
    monkeypatch.setattr(subprocess, "run", agent)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    monitor["upload_results"](tmp_path)
    assert calls == names[:expected]
    assert calls[:3] == names[:3]
    assert now == 40


def test_failed_final_summary_excludes_periodic_json_and_charts(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = monitor["main"].__globals__
    uploaded: list[str] = []

    class CPU:
        def read(self) -> tuple[int, int, int, int]:
            return (1, 1, 0, 0)

    class Memory:
        calls = 0

        def read(self) -> dict[str, Any]:
            self.calls += 1
            return snapshot(usage_bytes=128 if self.calls == 1 else 2048, oom_kill_total=self.calls)

    scope["Accounting"], scope["MemoryAccounting"] = CPU, Memory

    def chart(output: Path, **kwargs: Any) -> bool:
        # Seed actual periodic output using the same finalization path.
        for name in ("cpu.png", "memory.png"):
            (output / name).write_bytes(b"periodic")
        return True

    scope["render"] = scope["render_memory"] = chart
    original_write = Path.write_text
    ready = False

    def write(path: Path, *args: Any, **kwargs: Any) -> Any:
        if ready and path.name == "summary.json":
            raise PermissionError("final summary is read-only")
        return original_write(path, *args, **kwargs)

    def agent(args: list[str], **kwargs: Any) -> None:
        if args[1] == "artifact":
            uploaded.append(Path(args[-1]).name)

    class Child:
        def wait(self) -> int:
            nonlocal ready
            output = next((Path("cpu-metrics/job")).iterdir())
            # Independently seed a valid previous refresh before blocking the final write.
            (output / "cpu.csv").write_text("interval_seconds,cores,partial\n1,2,0\n")
            write_memory(output, [snapshot()])
            scope["render_and_publish"](output, 60)
            ready = True
            uploaded.clear()
            return 7

    # Execute the real samplers on join, after the seeded refresh, to avoid racing fixture writes.
    class Thread:
        def __init__(self, target: Any, **kwargs: Any) -> None:
            self.target = target

        def start(self) -> None:
            pass

        def join(self, **kwargs: Any) -> None:
            if self.target.__name__ != "snapshots":
                self.target()

        def is_alive(self) -> bool:
            return False

    monkeypatch.setattr(scope["threading"], "Thread", Thread)
    monkeypatch.setattr(Path, "write_text", write)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: Child())
    monkeypatch.setattr(subprocess, "run", agent)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    monkeypatch.setattr(sys, "argv", ["monitor", "--", "unused"])
    assert monitor["main"]() == 7
    assert uploaded == ["cpu.csv", "memory.csv"]
    output = next(Path("cpu-metrics/job").iterdir())
    rows = list(csv.DictReader((output / "memory.csv").open()))
    assert int(rows[-1]["oom_kill_total"]) - int(rows[0]["oom_kill_total"]) == 1
    assert json.loads((output / "summary.json").read_text())["memory"]["events"]["oom_kill"] == 0


def test_real_blocked_ram_flush_does_not_block_cpu_csv_upload(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = monitor["main"].__globals__
    real_thread = scope["threading"].Thread
    blocked = scope["threading"].Event()
    release = scope["threading"].Event()
    workers: list[Any] = []

    class Worker(threading.Thread):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            workers.append(self)

        def join(self, timeout: float | None = None) -> None:
            # Exercise real contention with a shorter shutdown budget, not simulated liveness.
            super().join(timeout=min(timeout or 0.25, 0.25))

    class CPU:
        def read(self) -> tuple[int, int, int, int]:
            return (1, 1, 0, 0)

    class Memory:
        def read(self) -> dict[str, Any]:
            return snapshot()

    original_open = Path.open

    class Stream:
        def __init__(self, stream: Any) -> None:
            self.stream = stream

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: Any) -> Any:
            return self.stream.__exit__(*args)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.stream, name)

        def flush(self) -> None:
            if not release.is_set():
                blocked.set()
                if not release.wait(5):
                    raise TimeoutError("test did not release RAM flush")
            self.stream.flush()

    def open_file(path: Path, *args: Any, **kwargs: Any) -> Any:
        stream = original_open(path, *args, **kwargs)
        return Stream(stream) if path.name == "memory.csv" and args[:1] == ("w",) else stream

    class Child:
        def wait(self) -> int:
            assert blocked.wait(2)
            return 7

    uploaded: dict[str, bytes] = {}

    def agent(args: list[str], **kwargs: Any) -> None:
        path = Path(args[-1])
        uploaded[path.name] = path.read_bytes()

    scope["Accounting"], scope["MemoryAccounting"] = CPU, Memory
    monkeypatch.setattr(scope["threading"], "Thread", Worker)
    monkeypatch.setattr(Path, "open", open_file)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: Child())
    monkeypatch.setattr(subprocess, "run", agent)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    monkeypatch.setattr(sys, "argv", ["monitor", "--", "unused"])
    try:
        assert monitor["main"]() == 7
        assert set(uploaded) == {"cpu.csv"}
        rows = list(csv.DictReader(uploaded["cpu.csv"].decode().splitlines()))
        assert rows[-1]["partial"] == "1"
        assert not release.is_set()
    finally:
        release.set()
        for worker in workers:
            real_thread.join(worker, timeout=2)
        assert all(not worker.is_alive() for worker in workers)


@pytest.mark.parametrize("cpu_enabled", [False, True])
def test_first_memory_row_failure_preserves_observed_state(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    cpu_enabled: bool,
) -> None:
    class CPU:
        def read(self) -> tuple[int, int, int, int]:
            return (1, 1, 0, 0)

    class Memory:
        def read(self) -> dict[str, Any]:
            return snapshot(usage_bytes=4096)

    def unavailable() -> NoReturn:
        raise OSError("no CPU")

    original = csv.DictWriter.writerow

    def write(writer: Any, row: dict[str, Any]) -> Any:
        if row.get("partial") == 0:
            raise OSError("first RAM row lost")
        return original(writer, row)

    scope = monitor["main"].__globals__
    scope["Accounting"] = CPU if cpu_enabled else unavailable
    scope["MemoryAccounting"] = Memory
    scope["render"] = scope["render_memory"] = lambda *args, **kwargs: False
    captured: list[dict[str, Any]] = []
    memory_csv_lines: list[list[str]] = []

    def agent(args: list[str], **kwargs: Any) -> None:
        if args[1] == "artifact":
            path = Path(args[-1])
            if path.name == "summary.json":
                captured.append(json.loads(path.read_text()))
            elif path.name == "memory.csv":
                memory_csv_lines.append(path.read_text().splitlines())

    monkeypatch.setattr(csv.DictWriter, "writerow", write)
    monkeypatch.setattr(subprocess, "run", agent)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job")
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", "raise SystemExit(7)"])
    assert monitor["main"]() == 7
    summary = captured[0]
    assert ("average_cores" in summary) == cpu_enabled
    assert len(memory_csv_lines) == 1
    assert len(memory_csv_lines[0]) == 1 and "usage_bytes" in memory_csv_lines[0][0]
    memory = summary["memory"]
    assert memory["sampled_peak_bytes"] == memory["last_usage_bytes"] == 4096
    assert memory["samples"] == 0 and memory["window_complete"] is False
    assert memory["cgroup_path"] == "/container"
    assert "first RAM row lost" in memory["errors"]
    assert all(value is None for value in memory["events"].values())


@pytest.mark.parametrize("cpu_enabled", [False, True])
def test_final_memory_csv_read_failure_uses_saved_state(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    cpu_enabled: bool,
) -> None:
    if cpu_enabled:
        (tmp_path / "cpu.csv").write_text("interval_seconds,cores,partial\n1,2,0\n")
    write_memory(tmp_path, [snapshot(usage_bytes=4096)])
    scope = monitor["collect_summary"].__globals__
    original = scope["csv_rows"]

    def failing(output: Path, name: str, timeout: float | None = None) -> Any:
        if name == "memory.csv":
            raise OSError("final memory read failed")
        return original(output, name, timeout=timeout)

    monkeypatch.setitem(scope, "csv_rows", failing)
    final_memory = {
        "complete": True,
        "errors": [],
        "peak": 4096,
        "latest": snapshot(usage_bytes=4096),
        "elapsed": 5.0,
    }
    _, _, summary = monitor["collect_summary"](tmp_path, final_memory)
    memory = summary["memory"]
    assert memory["sampled_peak_bytes"] == 4096
    assert memory["samples"] is None
    assert memory["window_complete"] is False
    assert all(value is None for value in memory["events"].values())
    assert "final memory read failed" in " ".join(memory["errors"])
    assert ("average_cores" in summary) is cpu_enabled
    assert json.loads((tmp_path / "summary.json").read_text()) == summary


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signal_during_final_uploads_preserves_exit_status_and_uploads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: int
) -> None:
    job = "upload-signal-job"
    script = wrapper_script("exit 7", write_stub_monitor(tmp_path / "stub_monitor.py"))
    event_log = install_agent_stub(tmp_path, monkeypatch, job)
    agent = tmp_path / "bin" / "buildkite-agent"
    agent.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$*" >> "$EVENT_LOG"\n'
        'case "$3" in\n'
        "  cpu-metrics/*/run-*/cpu.csv)\n"
        "    printf uploading > uploading_cpu\n"
        "    sleep 2\n"
        "    ;;\n"
        "esac\n"
    )
    agent.chmod(0o755)
    monkeypatch.delenv("BUILDKITE_SHELL", raising=False)
    status = run_diagnosed(
        script, monkeypatch, ready=(tmp_path / "uploading_cpu").exists, signum=signum
    )
    assert status == 7
    finished = json.loads((tmp_path / f"ci-diagnostics/{job}/finished.json").read_text())
    assert finished["exit_status"] == 7
    uploaded_names = [
        Path(line.split()[-1]).name
        for line in event_log.read_text().splitlines()
        if line.startswith("artifact upload cpu-metrics/")
    ]
    assert "cpu.csv" in uploaded_names
    assert "memory.csv" in uploaded_names
    assert "summary.json" in uploaded_names


@pytest.mark.parametrize("failure", ["self_sigkill", "closed_stderr", "self_sigkill_closed_stderr"])
def test_marker_check_failures_still_run_command_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    job = f"probe-{failure}"
    legacy = tmp_path / "cpu-metrics" / job
    legacy.mkdir(parents=True)
    fixed = [f"cpu-metrics/{job}/{name}" for name in ("cpu.csv", "cpu.png", "summary.json")]
    for name in ("cpu.csv", "cpu.png", "summary.json"):
        (legacy / name).write_text("stale")
    command = f"{shlex.quote(sys.executable)} -c " + shlex.quote(
        "from pathlib import Path; p = Path('launched'); "
        "p.write_text((p.read_text() if p.exists() else '') + 'x'); raise SystemExit(7)"
    )
    script = wrapper_script(command, write_stub_monitor(tmp_path / "stub_monitor.py"))
    event_log = install_agent_stub(tmp_path, monkeypatch, job)
    grep_shim = tmp_path / "bin" / "grep"
    if "self_sigkill" in failure:
        grep_shim.write_text("#!/bin/sh\nkill -KILL $$\n")
    else:
        grep_shim.write_text("#!/bin/sh\nexit 2\n")
    grep_shim.chmod(0o755)
    monkeypatch.delenv("BUILDKITE_SHELL", raising=False)

    if "closed_stderr" in failure:
        read_end, write_end = os.pipe()
        os.close(read_end)
        try:
            result = subprocess.run(
                ["/bin/bash", "-e", "-c", script],
                cwd=tmp_path,
                stdout=subprocess.PIPE,
                stderr=write_end,
                timeout=60,
            )
        finally:
            os.close(write_end)
    else:
        result = subprocess.run(
            ["/bin/bash", "-e", "-c", script],
            cwd=tmp_path,
            capture_output=True,
            timeout=60,
        )
    assert result.returncode == 7
    assert (tmp_path / "launched").read_text() == "x"
    uploaded = [
        line.split()[-1]
        for line in event_log.read_text().splitlines()
        if line.startswith("artifact upload ")
    ]
    assert uploaded and not set(uploaded) & set(fixed)
    assert all(Path(path).parent.name.startswith("run-") for path in uploaded)


def test_delayed_ram_init_excluded_from_cpu_duration(
    tmp_path: Path, monitor: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    class CPU:
        def __init__(self) -> None:
            self.calls = 0

        def read(self) -> tuple[float, float, float, float]:
            self.calls += 1
            return (1.0 + 0.1 * self.calls, 1.0 + 0.1 * self.calls, 0.0, 0.0)

    def slow_unavailable_memory() -> NoReturn:
        time.sleep(0.7)
        raise OSError("RAM controller unavailable")

    scope = monitor["main"].__globals__
    scope["Accounting"] = CPU
    scope["MemoryAccounting"] = slow_unavailable_memory
    scope["render"] = scope["render_memory"] = lambda *args, **kwargs: False
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BUILDKITE_JOB_ID", raising=False)
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", "raise SystemExit(0)"])
    assert monitor["main"]() == 0
    output = next((tmp_path / "cpu-metrics/local").iterdir())
    summary = json.loads((output / "summary.json").read_text())
    assert summary["duration_seconds"] < 0.5
    assert "memory" not in summary


@pytest.mark.parametrize("cpu_enabled", [False, True])
def test_ram_worker_start_failure_preserves_baseline_and_error(
    tmp_path: Path,
    monitor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    cpu_enabled: bool,
) -> None:
    class CPU:
        def read(self) -> tuple[int, int, int, int]:
            return (1, 1, 0, 0)

    def unavailable() -> NoReturn:
        raise OSError("no CPU")

    class Memory:
        def read(self) -> dict[str, Any]:
            return snapshot(usage_bytes=4096)

    real_thread = threading.Thread

    class FailingRamThread:
        def __init__(self, target: Any, **kwargs: Any) -> None:
            self.target = target
            self.thread = real_thread(target=target, **kwargs)

        def start(self) -> None:
            if self.target.__name__ == "sample_memory":
                raise RuntimeError("can't start new thread")
            self.thread.start()

        def join(self, timeout: float | None = None) -> None:
            self.thread.join(timeout=timeout)

        def is_alive(self) -> bool:
            return self.thread.is_alive()

    scope = monitor["main"].__globals__
    scope["Accounting"] = CPU if cpu_enabled else unavailable
    scope["MemoryAccounting"] = Memory
    scope["render"] = scope["render_memory"] = lambda *args, **kwargs: False
    captured: list[dict[str, Any]] = []

    def agent(args: list[str], **kwargs: Any) -> None:
        if args[1] == "artifact" and Path(args[-1]).name == "summary.json":
            captured.append(json.loads(Path(args[-1]).read_text()))

    monkeypatch.setattr(scope["threading"], "Thread", FailingRamThread)
    monkeypatch.setattr(subprocess, "run", agent)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "ram-start-fail")
    monkeypatch.setattr(sys, "argv", ["monitor", "--", sys.executable, "-c", "raise SystemExit(7)"])
    assert monitor["main"]() == 7
    assert len(captured) == 1
    summary = captured[0]
    assert ("average_cores" in summary) is cpu_enabled
    memory = summary["memory"]
    assert memory["sampled_peak_bytes"] == memory["last_usage_bytes"] == 4096
    assert memory["samples"] == 0
    assert memory["window_complete"] is False
    assert any("can't start new thread" in err for err in memory["errors"])
    assert all(value is None for value in memory["events"].values())
