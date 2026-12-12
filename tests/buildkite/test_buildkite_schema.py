# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Schema checks use host dependencies only."""

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from jsonschema import Draft7Validator

from tests.helpers.paths import REPO_ROOT
from tools.pre_commit.check_buildkite_schema import SCHEMA, validate

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_all_rendered_pipelines_validate() -> None:
    assert validate(REPO_ROOT) == []


@pytest.mark.parametrize(  # type: ignore[misc]
    "change",
    [{"unknown_field": 3}, {"timeout_in_minutes": "bad"}, {"mirror_hardwares": "l4_1"}],
)
def test_schema_rejects_invalid_rendered_steps(change: dict[str, object]) -> None:
    validator = Draft7Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    pipeline: dict[str, Any] = {"steps": [{"command": "true"}]}
    assert not list(validator.iter_errors(pipeline))
    broken = copy.deepcopy(pipeline)
    broken["steps"][0].update(change)
    assert list(validator.iter_errors(broken))


@pytest.mark.parametrize("field", ["env_typo", "agents_typo"])  # type: ignore[misc]
def test_validator_rejects_unknown_top_level_fields(tmp_path: Path, field: str) -> None:
    shutil.copytree(REPO_ROOT / ".buildkite", tmp_path / ".buildkite")
    pipeline = tmp_path / ".buildkite/typo.yml"
    pipeline.write_text(f"steps:\n  - command: 'true'\n{field}: {{}}\n")
    assert any(f"unknown top-level fields: {field}" in error for error in validate(tmp_path))
    pipeline.write_text("steps:\n  - command: 'true'\nenv: {}\nagents: {}\n")
    assert validate(tmp_path) == []


def test_entry_pipeline_is_not_expanded(tmp_path: Path) -> None:
    shutil.copytree(REPO_ROOT / ".buildkite", tmp_path / ".buildkite")
    entry = tmp_path / ".buildkite/pipeline.yml"
    entry.write_text(
        "steps:\n  - key: select-ci-steps\n    command: 'true'\n    mirror_hardwares: l4_1\n"
    )
    assert any("pipeline.yml" in error for error in validate(tmp_path))
    entry.write_text(
        "steps:\n  - key: select-ci-steps\n    command: 'true'\n    agents: {queue: cpu}\n"
    )
    (tmp_path / ".buildkite/downstream.yml").write_text(
        "steps:\n  - command: 'true'\n    mirror_hardwares: l4_1\n"
    )
    assert validate(tmp_path) == []


def test_nested_error_reports_field(tmp_path: Path) -> None:
    shutil.copytree(REPO_ROOT / ".buildkite", tmp_path / ".buildkite")
    (tmp_path / ".buildkite/group.yml").write_text(
        "steps:\n  - group: E2E\n    steps:\n      - command: 'true'\n        timeout_in_minutes: bad\n"
    )
    errors = validate(tmp_path)
    assert any(
        "steps/0/steps/0/timeout_in_minutes" in error and "integer" in error for error in errors
    )
    assert all(len(error) < 1000 for error in errors)


@pytest.mark.parametrize("steps", ["[]", "[{command: 'true', key: unrelated}]"])  # type: ignore[misc]
def test_missing_entry_step(tmp_path: Path, steps: str) -> None:
    shutil.copytree(REPO_ROOT / ".buildkite", tmp_path / ".buildkite")
    (tmp_path / ".buildkite/pipeline.yml").write_text(f"steps: {steps}\n")
    assert any("missing select-ci-steps" in error for error in validate(tmp_path))


def test_entry_requires_upload_command(tmp_path: Path) -> None:
    shutil.copytree(REPO_ROOT / ".buildkite", tmp_path / ".buildkite")
    path = tmp_path / ".buildkite/pipeline.yml"
    pipeline = yaml.safe_load(path.read_text())
    step = next(s for s in pipeline["steps"] if s.get("key") == "select-ci-steps")
    original = step.pop("command", step.pop("commands", None))
    assert isinstance(original, (str, list))
    commands = [original] if isinstance(original, str) else original
    extra: dict[str, Any]
    for extra in ({}, {"command": "   "}, {"commands": []}, {"commands": [" "]}):
        path.write_text(yaml.safe_dump({"steps": [{**step, **extra}]}))
        assert any("select-ci-steps requires" in error for error in validate(tmp_path))
    for field in ("command", "commands"):
        step[field] = commands
        path.write_text(yaml.safe_dump(pipeline))
        assert validate(tmp_path) == []
        del step[field]


@pytest.mark.parametrize("grouped", [True, False])  # type: ignore[misc]
def test_command_unknown_field(tmp_path: Path, grouped: bool) -> None:
    shutil.copytree(REPO_ROOT / ".buildkite", tmp_path / ".buildkite")
    step = {"command": "true", "timeout_in_minute": 3}
    pipeline = {"steps": [{"group": "E2E", "steps": [step]} if grouped else step]}
    (tmp_path / ".buildkite/invalid.yml").write_text(yaml.safe_dump(pipeline))
    errors = validate(tmp_path)
    assert any("timeout_in_minute" in error for error in errors)
    assert not any("not of type 'object'" in error for error in errors)
