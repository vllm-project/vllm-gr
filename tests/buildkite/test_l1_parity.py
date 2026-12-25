# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host checks for the optional paired L1 run."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import yaml

from benchmarks.baseline import read_json, write_json
from tests.helpers.paths import REPO_ROOT
from tools.ci.l1_parity import Recorder, compare, main, record, selection

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def recording(lane: str) -> dict[str, Any]:
    return dict(
        lane=lane,
        commit="a" * 40,
        build="same",
        job=lane,
        args=selection(),
        status=0,
        device=None if lane == "cpu" else "NVIDIA L4",
        collect_seconds=3,
        pytest_seconds=9,
        ids=["case[a]", "case[b]"],
        outcomes={
            "case[a]": {"setup": "passed", "call": "passed", "teardown": "passed"},
            "case[b]": {"setup": "skipped", "teardown": "passed"},
        },
    )


def test_parity_is_opt_in_and_uses_the_cuda_image_without_a_gpu_request() -> None:
    directory = REPO_ROOT / ".buildkite"
    steps = yaml.safe_load((directory / "ci-steps.yml").read_text())["steps"]
    (upload,) = [s for s in steps if s.get("key") == "upload-l1-parity"]
    assert "L1_PARITY" in upload["if"] and upload["depends_on"] == "cuda-image-build"
    cpu, gpu, summary = yaml.safe_load((directory / "l1-parity.yml").read_text())["steps"]
    preset = yaml.safe_load((directory / "common/ci_mirror_hardwares.yml").read_text())
    l4 = preset["mirror_hardwares"][gpu["mirror_hardwares"]]
    container = cpu["plugins"][0]["kubernetes"]["podSpec"]["containers"][0]
    assert container["image"] == l4["plugins"][0]["kubernetes"]["podSpec"]["containers"][0]["image"]
    assert "nvidia.com/gpu" not in str(cpu) and cpu["agents"] != l4["agents"]
    assert summary["depends_on"] == [cpu["key"], gpu["key"]]
    assert "(l1) and (cpu_test and not gpu_test and not npu_test and not mlu_test)" in selection()


def test_worker_collections_must_match() -> None:
    recorder = Recorder()
    recorder.pytest_xdist_node_collection_finished(None, ["a", "b"])
    with pytest.raises(ValueError, match="collections differ"):
        recorder.pytest_xdist_node_collection_finished(None, ["a"])


def phases(**reports: str) -> dict[str, str]:
    recorder = Recorder()
    for when, outcome in reports.items():
        recorder.pytest_runtest_logreport(
            SimpleNamespace(
                nodeid="case[b]",
                when=when,
                outcome=outcome,
                skipped=outcome == "skipped",
                failed=outcome == "failed",
            )
        )
    result: dict[str, str] = recorder.outcomes["case[b]"]
    return result


def test_setup_skip_differs_from_teardown_skip() -> None:
    cpu, l4 = recording("cpu"), recording("l4")
    cpu["outcomes"]["case[b]"] = phases(setup="skipped", teardown="passed")
    l4["outcomes"]["case[b]"] = phases(setup="passed", call="passed", teardown="skipped")
    result = compare(cpu, l4)
    assert not result["coverage_matches"]
    assert result["cpu"]["counts"]["call"] == {"passed": 1}
    assert result["l4"]["counts"]["call"] == {"passed": 2}
    assert result["differences"] == {
        "case[b]": {
            "cpu": {"setup": "skipped", "teardown": "passed"},
            "l4": {"setup": "passed", "call": "passed", "teardown": "skipped"},
        }
    }


def test_teardown_failure_does_not_erase_a_passed_call() -> None:
    cpu, l4 = recording("cpu"), recording("l4")
    reports = phases(setup="passed", call="passed", teardown="failed")
    assert reports["call"] == "passed" and reports["teardown"] == "failed"
    cpu["outcomes"]["case[b]"] = l4["outcomes"]["case[b]"] = reports
    assert not compare(cpu, l4)["coverage_matches"]


def test_passing_setup_and_teardown_alone_do_not_qualify() -> None:
    cpu, l4 = recording("cpu"), recording("l4")
    for run in (cpu, l4):
        run["outcomes"]["case[a]"]["call"] = "skipped"
    assert not compare(cpu, l4)["coverage_matches"]


def test_missing_call_after_successful_setup_is_incomplete() -> None:
    cpu, l4 = recording("cpu"), recording("l4")
    del cpu["outcomes"]["case[a]"]["call"]
    with pytest.raises(ValueError, match="phase results"):
        compare(cpu, l4)


def test_parity_uses_job_queue_times_and_full_ids() -> None:
    cpu, l4 = recording("cpu"), recording("l4")
    build = {
        "id": "same",
        "jobs": [
            {
                "id": lane,
                "step_key": f"l1-parity-{lane}",
                "runnable_at": "2026-01-01T11:01:30Z",
                "started_at": "2026-01-01T11:02:00Z",
            }
            for lane in ("l4", "cpu")
        ],
    }
    result = compare(cpu, l4, build)
    assert result["coverage_matches"] and result["cpu"]["queue_seconds"] == 30
    assert compare(cpu, l4)["cpu"]["queue_seconds"] is None
    jobs = build["jobs"]
    assert isinstance(jobs, list)
    jobs[0]["step_key"] = "l1-parity-cpu"
    with pytest.raises(ValueError, match="another step"):
        compare(cpu, l4, build)
    jobs[0]["step_key"] = "l1-parity-l4"
    jobs[0]["started_at"] = "2026-01-01T11:00:00Z"
    with pytest.raises(ValueError, match="runnable"):
        compare(cpu, l4, build)
    cpu["outcomes"]["case[a]"], cpu["outcomes"]["case[b]"] = (
        cpu["outcomes"]["case[b]"],
        cpu["outcomes"]["case[a]"],
    )
    assert len(compare(cpu, l4)["differences"]) == 2
    cpu["ids"][0] = "case[c]"
    cpu["outcomes"]["case[c]"] = cpu["outcomes"].pop("case[a]")
    assert not compare(cpu, l4)["coverage_matches"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("build", "other"),
        ("commit", "b" * 40),
        ("args", ["other"]),
        ("ids", []),
        ("ids", ["case[a]"] * 2),
        ("outcomes", {}),
    ],
)  # type: ignore[misc]
def test_parity_rejects_incomplete_runs(field: str, value: object) -> None:
    cpu = recording("cpu")
    cpu[field] = value
    with pytest.raises(ValueError):
        compare(cpu, recording("l4"))


def test_equal_failures_do_not_qualify() -> None:
    cpu, l4 = recording("cpu"), recording("l4")
    cpu["status"] = l4["status"] = 1
    assert not compare(cpu, l4)["coverage_matches"]


def test_equal_subsets_do_not_qualify(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu, l4 = recording("cpu"), recording("l4")
    cpu["args"] = l4["args"] = ["-k", "one_case"]
    with pytest.raises(ValueError, match="selection"):
        compare(cpu, l4)
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k one_case")
    with pytest.raises(ValueError, match="PYTEST_ADDOPTS"):
        record("cpu")


def test_record_preserves_selection_with_pytest_addopts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run_pytest(args: list[str], plugins: list[Recorder]) -> int:
        # Model pytest prepending ini addopts in place without nesting xdist workers.
        assert args == selection()
        args[:0] = ["-v", "--strict-markers", "--strict-config"]
        (recorder,) = plugins
        recorder.pytest_xdist_node_collection_finished(None, ["case[b]"])
        recorder.outcomes["case[b]"] = phases(setup="passed", call="passed", teardown="passed")
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.setenv("BUILDKITE_COMMIT", "a" * 40)
    monkeypatch.setenv("BUILDKITE_BUILD_ID", "same")
    process = Mock()
    process.check_output.return_value = "a" * 40
    monkeypatch.setattr("tools.ci.l1_parity.subprocess", process)
    monkeypatch.setattr(pytest, "main", run_pytest)
    cuda = Mock()
    cuda.get_device_name.return_value = "NVIDIA L4"
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    for lane in ("cpu", "l4"):
        cuda.is_available.return_value = lane == "l4"
        monkeypatch.setenv("BUILDKITE_JOB_ID", lane)
        assert record(lane) == 0

    cpu = read_json(tmp_path / "l1-parity/cpu.json")
    l4 = read_json(tmp_path / "l1-parity/l4.json")
    assert cpu["args"] == l4["args"] == selection()
    assert compare(cpu, l4)["coverage_matches"]


def test_comparison_rejects_other_build_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for lane in ("cpu", "l4"):
        write_json(tmp_path / "l1-parity" / f"{lane}.json", recording(lane))
    monkeypatch.setenv("BUILDKITE_BUILD_ID", "other")
    monkeypatch.setenv("BUILDKITE_COMMIT", "a" * 40)
    monkeypatch.setattr("sys.argv", ["l1_parity", "compare"])
    with pytest.raises(ValueError, match="this build"):
        main()
