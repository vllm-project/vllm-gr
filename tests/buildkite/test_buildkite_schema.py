# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Schema checks use host dependencies only."""

import copy
import json
from typing import Any

import pytest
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
