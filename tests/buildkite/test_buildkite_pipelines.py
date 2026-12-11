# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check test and benchmark entry points in the Buildkite pipelines."""

from pathlib import Path

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT
from tools.pre_commit.check_buildkite_references import check_repository

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_buildkite_ready_runs_migrated_benchmarks() -> None:
    ready = yaml.safe_load((REPO_ROOT / ".buildkite/test-cuda-ready.yml").read_text())
    jobs = {step["key"]: step for step in ready["steps"] if "key" in step}
    assert "beam-v1-performance" in jobs
    assert "decode-benchmark" in jobs
    assert "test_beam_v1_performance_gpu.py" in jobs["beam-v1-performance"]["command"]
    assert "test_beam_v1_recall_gpu.py" in jobs["decode-benchmark"]["command"]
    assert "[compare]" not in jobs["beam-v1-performance"]["command"]
    assert "find-beam" not in jobs["beam-v1-performance"]["command"]
    merge = yaml.safe_load((REPO_ROOT / ".buildkite/test-cuda-merge.yml").read_text())
    assert "tests/e2e/test_beam_v1_performance_gpu.py" not in yaml.safe_dump(merge)


def test_all_buildkite_references_exist() -> None:
    assert check_repository(REPO_ROOT) == []


def _write(root: Path, relative: str, contents: str = "") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def test_buildkite_reference_check_finds_missing_paths(tmp_path: Path) -> None:
    _write(
        tmp_path,
        ".buildkite/pipeline.yml",
        """
steps:
  - group: nested
    steps:
      - command: >-
          pytest tests/missing.py::test_missing
      - commands:
          - bash tools/missing.sh
          - python3 .buildkite/upload.py --upload .buildkite/missing.yml
      - command: pytest tests/test_missing_baseline.py
        artifact_paths: generated/results/*.json
""",
    )
    _write(
        tmp_path,
        "tests/test_missing_baseline.py",
        'get_baseline_path("missing.json")\n',
    )

    errors = check_repository(tmp_path)

    assert any("tests/missing.py" in error for error in errors)
    assert any("tools/missing.sh" in error for error in errors)
    assert any(".buildkite/upload.py" in error for error in errors)
    assert any(".buildkite/missing.yml" in error for error in errors)
    assert any("baseline file does not exist" in error for error in errors)
    assert not any("generated/results" in error for error in errors)


def test_buildkite_reference_check_accepts_nested_commands_and_baselines(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        ".buildkite/pipeline.yml",
        """
steps:
  - group: outer
    steps:
      - group: inner
        steps:
          - command: python -m pytest -m l1 tests/test_example.py::test_example
          - commands:
              - bash tools/check.sh
              - python3 .buildkite/upload.py --upload .buildkite/tests.yml
          - command: pytest tests/e2e
            artifact_paths: generated/results/*.json
""",
    )
    _write(tmp_path, "tests/test_example.py")
    _write(tmp_path, "tests/e2e/test_benchmark.py", 'get_baseline_path("bench.json")\n')
    _write(tmp_path, "tests/baseline/bench.json", "{}\n")
    _write(tmp_path, "tools/check.sh")
    _write(tmp_path, ".buildkite/upload.py")
    _write(tmp_path, ".buildkite/tests.yml", "steps: []\n")

    assert check_repository(tmp_path) == []
