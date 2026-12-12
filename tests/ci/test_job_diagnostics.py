# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Keep failures visible even when a later attempt passes."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT
from tools.ci.job_diagnostics import summarize

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_npu_retries_only_explicit_agent_failures() -> None:
    presets = yaml.safe_load((REPO_ROOT / ".buildkite/common/ci_mirror_hardwares.yml").read_text())[
        "mirror_hardwares"
    ]
    rules = presets["a2b3_npu_1"]["retry"]["automatic"]
    assert rules == [
        {"exit_status": -1, "signal_reason": "none", "limit": 1},
        {"signal_reason": "agent_stop", "limit": 1},
        {"signal_reason": "agent_refused", "limit": 1},
    ]


def test_summary_preserves_first_failure_and_retry_pass(tmp_path: Path) -> None:
    for retry, outcome in [(0, "assertion evidence"), (1, "passed")]:
        directory = tmp_path / str(retry)
        directory.mkdir()
        data = {
            "step": "npu-test",
            "retry": retry,
            "category": outcome,
            "url": "https://buildkite.com/job",
        }
        for name in ("finished",) if retry == 0 else ("started", "finished"):
            (directory / f"{name}.json").write_text(json.dumps(data))
    report = summarize(tmp_path)
    assert "first failure [assertion evidence]" in report
    assert "latest attempt 1: passed" in report


def test_missing_finish_is_not_reported_as_success(tmp_path: Path) -> None:
    directory = tmp_path / "lost"
    directory.mkdir()
    (directory / "started.json").write_text(
        json.dumps({"step": "npu", "retry": 0, "url": "https://buildkite.com/job"})
    )
    assert "incomplete attempt" in summarize(tmp_path)


def test_wrapper_preserves_status_without_raw_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from tools.ci import job_diagnostics

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "test-job")
    monkeypatch.setattr(job_diagnostics, "agent", lambda *args: 1)
    original = subprocess.Popen

    uploads: list[tuple[str, ...]] = []

    def upload(*args: str) -> int:
        uploads.append(args)
        return 1

    monkeypatch.setattr(job_diagnostics, "agent", upload)

    def launch(args: list[str], **kwargs: Any) -> subprocess.Popen[str]:
        assert args == ["bash", "-e", "-o", "pipefail", "-c", "test command"]
        return original(
            [sys.executable, "-c", "print('fake-hf-secret'); raise SystemExit(7)"], **kwargs
        )

    monkeypatch.setattr(job_diagnostics.subprocess, "Popen", launch)
    assert job_diagnostics.run_command("test command") == 7
    directory = tmp_path / "ci-diagnostics/test-job"
    finished = json.loads((directory / "finished.json").read_text())
    assert finished["exit_status"] == 7
    assert finished["category"] == "command failure; inspect Buildkite job log"
    assert {p.name for p in directory.iterdir()} == {"started.json", "finished.json"}
    assert all("fake-hf-secret" not in p.read_text() for p in directory.iterdir())
    assert len(uploads) == 2


@pytest.mark.parametrize("failure", ["mkdir", "started.json", "finished.json"])  # type: ignore[misc]
@pytest.mark.parametrize("status", [0, 7])  # type: ignore[misc]
def test_diagnostic_io_failure_preserves_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, status: int
) -> None:
    import subprocess

    from tools.ci import job_diagnostics

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "test-job")
    monkeypatch.setattr(job_diagnostics, "agent", lambda *args: 1)
    original = subprocess.Popen
    launched = []

    def launch(args: list[str], **kwargs: Any) -> subprocess.Popen[str]:
        launched.append(args)
        return original([sys.executable, "-c", f"raise SystemExit({status})"], **kwargs)

    write = Path.write_text
    mkdir = Path.mkdir

    def write_text(path: Path, *args: Any, **kwargs: Any) -> int:
        if path.name == failure:
            raise OSError("disk full")
        return write(path, *args, **kwargs)

    def make_directory(path: Path, *args: Any, **kwargs: Any) -> None:
        if failure == "mkdir":
            raise OSError("disk full")
        mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)
    monkeypatch.setattr(Path, "mkdir", make_directory)
    monkeypatch.setattr(job_diagnostics.subprocess, "Popen", launch)
    assert job_diagnostics.run_command("test command") == status
    assert len(launched) == 1


@pytest.mark.parametrize("signum", [15, 2])  # type: ignore[misc]
def test_wrapper_forwards_signal_and_restores_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: int
) -> None:
    from tools.ci import job_diagnostics

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "signal-job")
    monkeypatch.setattr(job_diagnostics, "agent", lambda *args: 1)
    handlers = {}
    forwarded = []
    monkeypatch.setattr(job_diagnostics.signal, "getsignal", lambda sig: f"original-{sig}")
    monkeypatch.setattr(
        job_diagnostics.signal, "signal", lambda sig, handler: handlers.update({sig: handler})
    )
    monkeypatch.setattr(
        job_diagnostics.os, "killpg", lambda pid, sig: forwarded.append((pid, sig)), raising=False
    )

    class Child:
        pid = 123

        def wait(self) -> int:
            handlers[signum](signum, None)
            return -signum

    def launch(*args: Any, **kwargs: Any) -> Child:
        assert kwargs["start_new_session"]
        return Child()

    monkeypatch.setattr(job_diagnostics.subprocess, "Popen", launch)
    assert job_diagnostics.run_command("command") == 128 + signum
    assert forwarded == [(123, signum)]
    assert all(handler == f"original-{sig}" for sig, handler in handlers.items())
