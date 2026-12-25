# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import io
import json
import runpy
import subprocess
from collections.abc import Callable
from typing import cast
from unittest.mock import patch

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def classify(monkeypatch: pytest.MonkeyPatch) -> Callable[[], bool]:
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "42")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "main")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", "a" * 40)
    script = REPO_ROOT / ".buildkite/common/scripts/upload_pipeline.py"
    select = cast(Callable[[], set[str] | None], runpy.run_path(str(script))["select_ci_steps"])
    return lambda: select() is None


@pytest.mark.parametrize(  # type: ignore[misc]
    ("diff", "docs_only"),
    [
        (b"M\0docs/assets/logo.png\0A\0examples/README.md\0M\0mkdocs.yml\0", True),
        (b"M\0docs/guide.md\0M\0.buildkite/test-cuda-ready.yml\0", False),
        (b"M\0docs/design/runtime_patch_inventory.md\0", False),
        (b"M\0docs/design/patch_inventory.yaml\0", False),
        (b"M\0docs/cli/patches/vllm-0.34.0-gr-cli.patch\0", False),
        (b"D\0src.py\0A\0docs/guide.md\0", False),
        (b"D\0docs/guide.md\0A\0src.py\0", False),
        (b"D\0docs/old.md\0A\0docs/new.md\0", True),
        (b"", False),
        (b"M\0docs/guide.md", False),
        (b"M\0docs/guide.md\0A\0", False),
        (b"T\0docs/guide.md\0", False),
    ],
    ids=[
        "docs-only",
        "mixed-buildkite",
        "runtime-patch-inventory-markdown",
        "patch-inventory-yaml",
        "runtime-cli-patch",
        "code-to-docs",
        "docs-to-code",
        "docs-rename",
        "empty",
        "missing-terminator",
        "missing-path",
        "unsupported-status",
    ],
)
def test_classify_diff(classify: Callable[[], bool], diff: bytes, docs_only: bool) -> None:
    base = "b" * 40
    outputs = [
        subprocess.CompletedProcess([], 0, stdout=stdout)
        for stdout in (b"false\n", b"", base.encode() + b"\n", diff)
    ]
    with patch("subprocess.run", side_effect=outputs) as git:
        assert classify() is docs_only

    command = git.call_args.args[0]
    assert command[:2] == ["git", "diff"]
    assert "--no-renames" in command
    assert "-z" in command
    assert command[-3:] == [base, "a" * 40, "--"]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("pr", "base_branch"), [("false", "main"), ("42", "release")]
)
def test_other_builds_do_not_read_diff(
    classify: Callable[[], bool],
    monkeypatch: pytest.MonkeyPatch,
    pr: str,
    base_branch: str,
) -> None:
    monkeypatch.delenv("BUILDKITE_SOURCE", raising=False)
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", pr)
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", base_branch)
    with patch("subprocess.run") as git:
        assert classify() is False
        git.assert_not_called()


def test_git_failure_keeps_ci(classify: Callable[[], bool]) -> None:
    with patch("subprocess.run", side_effect=subprocess.CalledProcessError(1, "git")):
        assert classify() is False


HEAD = "a" * 40
PARENT = "b" * 40
MERGE = {"ref": "refs/heads/main", "activity_type": "pr_merge", "before": PARENT, "after": HEAD}


@pytest.fixture  # type: ignore[misc]
def main_push(classify: Callable[[], bool], monkeypatch: pytest.MonkeyPatch) -> Callable[[], bool]:
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "false")
    monkeypatch.setenv("BUILDKITE_BRANCH", "main")
    monkeypatch.setenv("BUILDKITE_SOURCE", "webhook")
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "push")
    monkeypatch.setenv("BUILDKITE_COMMIT", HEAD)
    for key in ("BUILDKITE_TAG", "BUILDKITE_REBUILT_FROM_BUILD_ID", "NIGHTLY"):
        monkeypatch.delenv(key, raising=False)
    return classify


def _git_results(diff: bytes) -> list[subprocess.CompletedProcess[bytes]]:
    return [
        subprocess.CompletedProcess([], 0, stdout=f"{HEAD}\n{PARENT}\n".encode()),
        subprocess.CompletedProcess([], 0, stdout=diff),
    ]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("events", "skip"),
    [
        ([MERGE], True),
        ([dict(MERGE, before="c" * 40)], False),  # Earlier commits in the same push.
        ([dict(MERGE, after="c" * 40)], False),
        ([dict(MERGE, ref="refs/heads/release")], False),
        ([dict(MERGE, activity_type="push")], False),
        ([MERGE, MERGE], False),
        ([], False),
        ({"message": "rate limited"}, False),
    ],
)
def test_main_merge_requires_exact_range(
    main_push: Callable[[], bool], events: object, skip: bool
) -> None:
    response = io.BytesIO(json.dumps(events).encode())
    with (
        patch("subprocess.run", side_effect=_git_results(b"M\0docs/assets/wechat.jpg\0")) as git,
        patch("urllib.request.urlopen", return_value=response),
    ):
        assert main_push() is skip
    assert git.call_args.args[0][-3:] == [PARENT, HEAD, "--"]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("key", "value"),
    [
        ("BUILDKITE_BRANCH", "release"),
        ("BUILDKITE_SOURCE", "schedule"),
        ("BUILDKITE_SOURCE", "ui"),
        ("BUILDKITE_GITHUB_EVENT", "release"),
        ("BUILDKITE_TAG", "main"),
        ("BUILDKITE_REBUILT_FROM_BUILD_ID", "123"),
        ("NIGHTLY", "1"),
    ],
)
def test_other_main_builds_keep_ci(
    main_push: Callable[[], bool], monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    monkeypatch.setenv(key, value)
    with patch("subprocess.run") as git:
        assert not main_push()
        git.assert_not_called()


def test_mixed_main_merge_avoids_lookup(main_push: Callable[[], bool]) -> None:
    diff = b"M\0docs/guide.md\0M\0src.py\0"
    with (
        patch("subprocess.run", side_effect=_git_results(diff)),
        patch("urllib.request.urlopen") as api,
    ):
        assert not main_push()
        api.assert_not_called()


def test_activity_timeout_keeps_ci(main_push: Callable[[], bool]) -> None:
    with (
        patch("subprocess.run", side_effect=_git_results(b"M\0README.md\0")),
        patch("urllib.request.urlopen", side_effect=TimeoutError),
    ):
        assert not main_push()


def test_unexpected_checkout_keeps_ci(
    main_push: Callable[[], bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUILDKITE_COMMIT", "c" * 40)
    with (
        patch("subprocess.run", side_effect=_git_results(b"M\0README.md\0")),
        patch("urllib.request.urlopen") as api,
    ):
        assert not main_push()
        api.assert_not_called()
