# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the protected comment selector without contacting Buildkite."""

import json
import runpy
import subprocess
from typing import Any
from unittest.mock import patch

import pytest
from jsonschema import Draft7Validator

from tests.helpers.paths import REPO_ROOT
from tools.pre_commit.check_buildkite_schema import SCHEMA

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
SHA = "a" * 40


@pytest.fixture  # type: ignore[misc]
def selector() -> dict[str, Any]:
    return runpy.run_path(str(REPO_ROOT / ".buildkite/common/scripts/comment_job.py"))


def payload() -> tuple[dict[str, Any], dict[str, str]]:
    return {
        "repository": {"full_name": "vllm-project/vllm-gr"},
        "action": "created",
        "issue": {"number": 123, "state": "open", "pull_request": {}},
        "comment": {"id": 765, "body": "/ci-cuda unit-tests", "user": {"id": 17}},
        "sender": {"id": 17},
    }, {
        "BUILDKITE_SOURCE": "webhook",
        "BUILDKITE_GITHUB_EVENT": "issue_comment",
        "BUILDKITE_GITHUB_COMMENT_ID": "765",
        "BUILDKITE_PIPELINE_SLUG": "vllm-gr-cuda-comment",
        "BUILDKITE_PULL_REQUEST": "123",
        "BUILDKITE_PULL_REQUEST_BASE_BRANCH": "main",
        "BUILDKITE_COMMIT": SHA,
        "GR_CI_MAINTAINER_IDS": "19 17",
    }


@pytest.mark.parametrize("device", ["cuda", "npu"])  # type: ignore[misc]
def test_all_existing_commands_have_one_platform_image(
    selector: dict[str, Any], device: str
) -> None:
    validator = Draft7Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    event, env = payload()
    env["BUILDKITE_PIPELINE_SLUG"] = f"vllm-gr-{device}-comment"
    for tier in ("ready", "merge", "nightly"):
        steps = selector["read"](f"test-{device}-{tier}.yml")["steps"]
        jobs = list(selector["commands"](steps))
        assert jobs
        for original in jobs:
            event["comment"]["body"] = f"/ci-{device} {original['key']}"
            target, key = selector["request"](event, env, SHA)
            if any(field in original for field in ("if", "branches", "skip")):
                with pytest.raises(ValueError, match="conditions"):
                    selector["pipeline"](target, key, SHA)
                continue
            result = selector["pipeline"](target, key, SHA)
            validator.validate(result)
            image, job = result["steps"]
            assert image["key"] == job["depends_on"] == f"{device}-image-build"
            assert "if" not in image and job["key"] == original["key"]
            assert job["timeout_in_minutes"] == original["timeout_in_minutes"]
            for step in (image, job):
                first = step["command"].splitlines()[0]
                assert first == f"git rev-parse HEAD | grep -Fxq {SHA} || exit 1"
            assert "mirror_hardwares" not in job
            assert job.get("env") == original.get("env")


@pytest.mark.parametrize(
    "body",
    [
        "",
        "/ci-npu unit-tests",
        "/ci-cuda",
        "text /ci-cuda unit-tests",
        "/ci-cuda unit-tests\n/ci-cuda unit-tests",
        "/ci-cuda unit-tests extra",
    ],
)  # type: ignore[misc]
def test_reject_bad_comment(selector: dict[str, Any], body: str) -> None:
    event, env = payload()
    event["comment"]["body"] = body
    with pytest.raises(ValueError):
        selector["request"](event, env, SHA)


@pytest.mark.parametrize(
    "field,value",
    [
        ("GR_CI_MAINTAINER_IDS", "117"),
        ("GR_CI_MAINTAINER_IDS", ""),
        ("BUILDKITE_SOURCE", "api"),
        ("BUILDKITE_GITHUB_COMMENT_ID", "766"),
        ("BUILDKITE_GITHUB_COMMENT_ID", ""),
        ("BUILDKITE_GITHUB_EVENT", "pull_request"),
        ("BUILDKITE_PIPELINE_SLUG", "vllm-gr"),
        ("BUILDKITE_PULL_REQUEST", "42"),
        ("BUILDKITE_COMMIT", "b" * 40),
        ("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", "b" * 40),
        ("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "other"),
    ],
)  # type: ignore[misc]
def test_reject_untrusted_or_stale_build(selector: dict[str, Any], field: str, value: str) -> None:
    event, env = payload()
    env[field] = value
    with pytest.raises(ValueError):
        selector["request"](event, env, SHA)


@pytest.mark.parametrize(
    "key",
    ["l3-gpu-system", "npu-decode-benchmark", "unit-tests;echo", "cuda-image-build", "not-a-job"],
)  # type: ignore[misc]
def test_reject_unknown_group_or_other_platform(selector: dict[str, Any], key: str) -> None:
    with pytest.raises(ValueError):
        selector["pipeline"]("cuda", key, SHA)


@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [
        ("depends_on", "unit-tests"),
        ("if", 'build.env("OPT_IN") == "1"'),
        ("branches", "main"),
        ("skip", "disabled"),
    ],
)
def test_reject_other_prerequisites(
    selector: dict[str, Any], monkeypatch: pytest.MonkeyPatch, field: str, value: str
) -> None:
    read = selector["read"]

    def dependency(name: str) -> Any:
        data = read(name)
        if name == "test-cuda-ready.yml":
            data["steps"][0][field] = value
        return data

    monkeypatch.setitem(selector["pipeline"].__globals__, "read", dependency)
    with pytest.raises(ValueError):
        selector["pipeline"]("cuda", "beam-v1-performance", SHA)


def test_authorization_precedes_upload(
    selector: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    event, env = payload()
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", raising=False)
    with (
        patch.object(subprocess, "check_output") as read,
        patch.object(subprocess, "run") as upload,
    ):
        read.side_effect = [json.dumps(event).encode(), SHA]
        selector["main"]()
        upload.assert_called_once()
        assert upload.call_args.args[0] == ["buildkite-agent", "pipeline", "upload"]
        upload.reset_mock()
        monkeypatch.delenv("BUILDKITE_GITHUB_COMMENT_ID")
        read.side_effect = [json.dumps(event).encode(), SHA]
        with pytest.raises(ValueError, match="authorized"):
            selector["main"]()
        upload.assert_not_called()
