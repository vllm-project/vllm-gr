# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check test and benchmark entry points in the Buildkite pipelines."""

import json
import os
import shlex
import subprocess
import sys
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
    assert jobs["beam-v1-performance"]["label"] == "Beam Search Performance Test"
    assert "decode-benchmark" in jobs
    beam = jobs["beam-v1-performance"]
    assert "test_beam_v1_performance_gpu.py" in beam["command"]
    output = beam["env"]["V1_PERF_OUTPUT_DIR"]
    assert f"{output}/result_*.json" in beam["artifact_paths"]
    assert f"{output}/beam_v1_performance.json" in beam["artifact_paths"]
    assert "test_beam_search_recall_gpu.py" in jobs["decode-benchmark"]["command"]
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
      - command: pytest tests/test_ok.py; echo done
      - command: pytest 'tests/test;quoted.py' && echo done
      - commands:
          - python tools/missing.py&& echo done
          - python3 .buildkite/upload.py --upload .buildkite/missing.yml
      - command: pytest tests/test_missing_baseline.py
        artifact_paths: generated/results/*.json
""",
    )
    _write(
        tmp_path,
        "tests/test_missing_baseline.py",
        'get_baseline_path(filename="missing.json")\n',
    )
    _write(tmp_path, "tests/test_ok.py")
    _write(tmp_path, "tests/test;quoted.py")

    errors = check_repository(tmp_path)

    assert any("tests/missing.py" in error for error in errors)
    assert any("tools/missing.py" in error for error in errors)
    assert any(".buildkite/upload.py" in error for error in errors)
    assert any(".buildkite/missing.yml" in error for error in errors)
    assert any("baseline file does not exist" in error for error in errors)
    assert not any("tests/test_ok.py" in error for error in errors)
    assert not any("tests/test;quoted.py" in error for error in errors)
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
    _write(
        tmp_path,
        "tests/e2e/test_benchmark.py",
        "from tests.e2e import baseline_source as gate\n"
        'get_baseline_path(filename="bench.json")\n'
        "get_baseline_path(gate.BASELINE)\n",
    )
    _write(tmp_path, "tests/e2e/baseline_source.py", 'BASELINE = "bench.json"\n')
    _write(tmp_path, "tests/baseline/bench.json", "{}\n")
    _write(tmp_path, "tools/check.sh")
    _write(tmp_path, ".buildkite/upload.py")
    _write(tmp_path, ".buildkite/tests.yml", "steps: []\n")

    assert check_repository(tmp_path) == []


@pytest.mark.parametrize(  # type: ignore[misc]
    ("pipeline", "key"),
    [("ready", "unit-tests"), ("merge", "merge-unit-tests")],
)
def test_cuda_unit_jobs_select_only_cpu_tests(pipeline: str, key: str) -> None:
    config = yaml.safe_load((REPO_ROOT / f".buildkite/test-cuda-{pipeline}.yml").read_text())
    job = next(step for step in config["steps"] if step.get("key") == key)
    args = shlex.split(job["command"])
    assert args[args.index("-m") + 1] == (
        "(l1) and (cpu_test and not gpu_test and not npu_test and not mlu_test)"
    )


def test_buildkite_nightly_targets_exist() -> None:
    for platform in ("cuda", "npu"):
        nightly = yaml.safe_load(
            (REPO_ROOT / f".buildkite/test-{platform}-nightly.yml").read_text()
        )
        for step in nightly["steps"]:
            for job in step.get("steps", (step,)):
                for arg in shlex.split(job["command"]):
                    if arg.startswith("tests/"):
                        target = arg.split("::", 1)[0]
                        assert (REPO_ROOT / target).exists(), f"{job['key']}: {target}"


def _assert_single_pytest_target(args: list[str], name: str) -> None:
    collected = subprocess.run(
        [sys.executable, *args[1:], "--collect-only", "-q"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert collected.returncode == 0, collected.stdout + collected.stderr
    assert f"<Function {name}>" in collected.stdout
    assert collected.stdout.count("<Function ") == 1


def test_npu_nightly_offline_benchmark_matrix(tmp_path: Path) -> None:
    nightly = yaml.safe_load((REPO_ROOT / ".buildkite/test-npu-nightly.yml").read_text())
    (job,) = [step for step in nightly["steps"] if step.get("key") == "npu-e2e-benchmark"]
    assert job["depends_on"] == "upload-npu-nightly-pipeline"
    assert job["mirror_hardwares"] == "a2b3_npu_1"
    assert job["env"]["VLLM_GR_TARGET_DEVICE"] == "npu"
    assert job["env"]["VLLM_PLUGINS"] == "vllm_gr,vllm_gr_ascend"
    assert "generated_data/benchmark_e2e/**/vllm-gr-npu-e2e.json" in job["artifact_paths"]
    preflight, separator, command = job["command"].partition("&&")
    assert separator
    check = shlex.split(preflight)
    assert check[:2] == ["python", "-c"]
    # Isolate the probe from any installed accelerator runtime on the CI host.
    (tmp_path / "torch.py").write_text(
        "import os, types\nnpu = types.SimpleNamespace(is_available=lambda: os.environ['VISIBLE'] == '1')\n"
    )
    for installed, visible in ((False, True), (True, False), (True, True)):
        if installed:
            (tmp_path / "torch_npu.py").touch()
        result = subprocess.run(
            [sys.executable, "-S", *check[1:]],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": "", "VISIBLE": str(int(visible))},
            capture_output=True,
            text=True,
        )
        assert (result.returncode == 0) == (installed and visible), result.stderr

    args = shlex.split(command)
    assert args[args.index("-m", args.index("pytest")) + 1] == "l4 and npu_test"
    assert "--run-slow" in args and "--strict-test-levels" in args
    assert args[-1] == "tests/e2e/test_npu_offline_benchmark.py"
    _assert_single_pytest_target(args, "test_npu_offline_benchmark_matrix")


def test_buildkite_npu_decode_benchmark() -> None:
    ready = yaml.safe_load((REPO_ROOT / ".buildkite/test-npu-ready.yml").read_text())
    (job,) = [step for step in ready["steps"] if step.get("key") == "npu-decode-benchmark"]
    assert job["depends_on"] == "upload-npu-ready-pipeline"
    assert job["mirror_hardwares"] == "a2b3_npu_1"
    assert job["timeout_in_minutes"] == 360
    args = shlex.split(job["command"])
    assert args[args.index("-m", args.index("pytest")) + 1] == "l4 and npu_test"
    assert "--run-slow" in args and "--strict-test-levels" in args
    assert args[-1] == "tests/e2e/test_beam_search_recall_npu.py"
    assert (REPO_ROOT / args[-1]).is_file()
    output = job["env"]["V1_RECALL_OUTPUT_DIR"]
    assert output == "v1_recall_results_npu"
    for suffix in ("json", "log", "txt", "md"):
        assert f"{output}/**/*.{suffix}" in job["artifact_paths"]
    baseline = REPO_ROOT / "tests/baseline/beam_v1_recall_npu.json"
    assert (job["env"].get("V1_RECALL_NPU_CALIBRATE") == "1") == (not baseline.exists())


def test_npu_ready_beam_search_performance() -> None:
    ready = yaml.safe_load((REPO_ROOT / ".buildkite/test-npu-ready.yml").read_text())
    (job,) = [s for s in ready["steps"] if s.get("key") == "npu-beam-search-performance"]
    assert job["label"] == "NPU Beam Search Performance Test"
    assert job["depends_on"] == "upload-npu-ready-pipeline"
    assert job["mirror_hardwares"] == "a2b3_npu_1"
    assert job["timeout_in_minutes"] == 180
    args = shlex.split(job["command"])
    assert args[args.index("-m", args.index("pytest")) + 1] == "l4 and npu_test"
    assert "--strict-test-levels" in args and "--run-slow" in args
    assert args[-1] == "tests/e2e/test_beam_search_performance_npu.py"
    assert (REPO_ROOT / args[-1]).is_file()
    root = job["env"]["PERF_OUTPUT_DIR"]
    assert root == "performance_results_npu"
    baseline = REPO_ROOT / "tests/baseline/beam_search_performance_npu.json"
    assert baseline.is_file()
    assert job["env"]["VLLM_GR_TARGET_DEVICE"] == "npu"
    assert job["env"]["VLLM_PLUGINS"] == "vllm_gr,vllm_gr_ascend"
    document = json.loads(baseline.read_text(encoding="utf-8"))
    assert set(document) == {"schema_version", "hardware_baselines"}
    assert document.get("schema_version") == 2
    assert isinstance(document.get("hardware_baselines"), dict)
    assert "V1_PERF_NPU_CALIBRATE" not in job["env"]
    _assert_single_pytest_target(args, "test_beam_search_performance_npu")
    assert set(job["artifact_paths"]) >= {
        f"{root}/result_*.json",
        f"{root}/{baseline.name}",
        f"{root}/run-*/result.json",
        f"{root}/run-*/b*/measurement.json",
        f"{root}/**/*.log",
    }
