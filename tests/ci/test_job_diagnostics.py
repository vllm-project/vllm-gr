# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Keep failures visible even when a later attempt passes."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT
from tools.ci.job_diagnostics import category, summarize

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_npu_retries_only_explicit_agent_failures() -> None:
    presets = yaml.safe_load((REPO_ROOT / ".buildkite/common/ci_mirror_hardwares.yml").read_text())[
        "mirror_hardwares"
    ]
    rules = presets["a2b3_npu_1"]["retry"]["automatic"]
    assert rules == [
        {"exit_status": -1, "limit": 1},
        {"signal_reason": "agent_stop", "limit": 1},
        {"signal_reason": "agent_refused", "limit": 1},
    ]


@pytest.mark.parametrize(  # type: ignore[misc]
    "status,text,expected",
    [
        (0, "out of memory", "passed"),
        (1, "OutOfMemoryError", "oom evidence"),
        (1, "Recall gate failed", "recall gate"),
        (1, "AssertionError", "assertion evidence"),
        (1, "timed out", "timeout evidence"),
    ],
)
def test_failure_categories(status: int, text: str, expected: str) -> None:
    assert category(status, text) == expected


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
        for name in ("started", "finished"):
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


def test_wrapper_preserves_nonzero_status_and_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from tools.ci import job_diagnostics

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "test-job")
    monkeypatch.setattr(job_diagnostics, "agent", lambda *args: 1)
    original = subprocess.Popen

    def launch(args: list[str], **kwargs: Any) -> subprocess.Popen[str]:
        import os

        if os.name == "nt":
            args[0] = "C:/Program Files/Git/bin/bash.exe"
        return original(args, **kwargs)

    monkeypatch.setattr(job_diagnostics.subprocess, "Popen", launch)
    assert job_diagnostics.run_command("echo AssertionError; exit 7") == 7
    finished = json.loads((tmp_path / "ci-diagnostics/test-job/finished.json").read_text())
    assert finished["exit_status"] == 7
    assert finished["category"] == "assertion evidence"
