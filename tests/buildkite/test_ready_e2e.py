# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import regex as re
import yaml

from tests.helpers.paths import REPO_ROOT
from tools.pre_commit.check_buildkite_schema import validate

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
BUILDKITE = REPO_ROOT / ".buildkite"
CUDA = "ready-l3-gpu-onerec-v1-scheduler"
NPU = "ready-l3-npu-e2e"
ASCEND_RUNTIME_CASES = (
    "tests/patch/test_patch_initialization.py::test_npu_spawn_patch_wraps_upstream_force_spawn_and_both_bindings",
    "tests/patch/test_patch_initialization.py::test_npu_spawn_patch_forces_spawn_only_when_npu_initialized",
    "tests/platforms/test_runtime_boundaries.py::test_native_ascend_backend_does_not_import_gr_adapter",
    "tests/platforms/test_runtime_boundaries.py::test_native_ascend_runners_import_without_gr_adapter",
    "tests/platforms/test_runtime_boundaries.py::test_native_ascend_owns_model_admission",
    "tests/platforms/test_runtime_wiring.py::test_partial_platform_failure_stops_common_plan_and_retains_cause",
    "tests/platforms/test_runtime_wiring.py::test_plugin_routes_validation_and_patches_through_selected_integration[npu]",
    "tests/v1/engine/test_user_kv_init.py::test_user_kv_driver_rejects_static_config[multi-rank]",
    "tests/v1/engine/test_user_kv_init.py::test_user_kv_engine_rejects_static_config_before_native_init[multi-rank]",
)
ASCEND_CLEANUP = "tests/utils/test_engine_shutdown.py::test_ascend_engine_cleanup_window"


@pytest.fixture  # type: ignore[misc]
def uploader(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "42")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "main")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", "a" * 40)
    return runpy.run_path(str(BUILDKITE / "common/scripts/upload_pipeline.py"))


@pytest.mark.parametrize(  # type: ignore[misc]
    ("path", "expected"),
    [
        (b"vllm_gr/v1/core/sched/scheduler_patch.py", {"cuda", "npu"}),
        (b"vllm_gr/config/execution.py", {"cuda", "npu"}),
        (b"vllm_gr/patch.py", {"cuda", "npu"}),
        (b"vllm_gr/plugin.py", {"cuda", "npu"}),
        (b"vllm_gr/platforms/interface.py", {"cuda", "npu"}),
        (b"vllm_gr/user_kv.py", {"cuda", "npu"}),
        (b"vllm_gr/engine/startup.py", {"cuda", "npu"}),
        (b"vllm_gr/entrypoints/beam_search/input_processor.py", {"cuda", "npu"}),
        (b"vllm_gr/entrypoints/beam_search/client.py", {"cuda", "npu"}),
        (b"vllm_gr/entrypoints/llm.py", {"cuda", "npu"}),
        (b"vllm_gr/sampling_params.py", {"cuda", "npu"}),
        (b"vllm_gr/v1/engine/core.py", {"cuda", "npu"}),
        (b"vllm_gr/v1/worker/model_runner_common.py", {"cuda", "npu"}),
        (b"vllm_gr/v1/beam/session.py", {"cuda", "npu"}),
        (b"vllm_gr/v1/worker/cuda/v2/model_runner.py", {"cuda"}),
        (b"vllm_gr/ops/cuda/beam_kv_cache.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_attn_gpu.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_prefix_calibrate.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_prefix_policy.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_short_suffix.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_short_suffix_fa2.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_prefix_kernels.py", {"cuda"}),
        (b"vllm_gr/platforms/npu/gr/worker.py", {"npu"}),
        (b"vllm_ascend_native/worker/model_runner.py", {"npu"}),
        (b"vllm_ascend_native/ops/triton/beam_kernel.py", {"npu"}),
        (b"tools/npu/build_xllm_binding.py", {"npu"}),
        (b"vllm_gr/v1/worker/musa/worker.py", set()),
        (b"vllm_gr/engine_extra/startup.py", set()),
        (b"tests/v1/engine/test_engine.py", set()),
        (b"vllm_ascend_native/README.md", set()),
    ],
)
def test_runtime_paths(uploader: dict[str, Any], path: bytes, expected: set[str]) -> None:
    assert uploader["_ready_e2e_platforms"]([path]) == expected


@pytest.mark.parametrize(  # type: ignore[misc]
    ("diff", "expected"),
    [
        (b"M\0tests/test_other.py\0", set()),
        (b"M\0docker/Dockerfile.ci\0", set()),
        (b"M\0docker/Dockerfile.npu.ci\0", set()),
        (b"M\0requirements/common.txt\0", set()),
        (b"M\0tests/baseline/beam_v1_recall_gpu.json\0", set()),
        (b"M\0vllm_gr/config/default_config.yaml\0", {CUDA, NPU}),
        (b"M\0vllm_gr/constraints/table.py\0", {CUDA, NPU}),
        (b"D\0vllm_gr/ops/cuda/a.py\0A\0docs/a.md\0", {CUDA}),
        (b"M\0vllm_gr/platforms/npu/a.py\0M\0vllm_gr/platforms/npu/b.py\0", {NPU}),
        (b"D\0vllm_gr/ops/cuda/a.py\0A\0vllm_ascend_native/ops/a.py\0", {CUDA, NPU}),
        (b"M\0vllm_gr/v1/core/sched/scheduler_patch.py\0", {CUDA, NPU}),
        (b"M\0truncated", {CUDA, NPU}),
    ],
)
def test_bootstrap_upload(
    uploader: dict[str, Any], monkeypatch: pytest.MonkeyPatch, diff: bytes, expected: set[str]
) -> None:
    path = BUILDKITE / "ci-steps.yml"
    monkeypatch.setattr(sys, "argv", ["uploader", "--upload", str(path)])
    outputs = [
        subprocess.CompletedProcess([], 0, stdout=data)
        for data in (b"false\n", b"", b"b" * 40 + b"\n", diff, b"")
    ]
    with patch("subprocess.run", side_effect=outputs) as run:
        assert uploader["main"]() == 0
    assert run.call_args.args[0] == ["buildkite-agent", "pipeline", "upload"]
    steps = yaml.safe_load(run.call_args.kwargs["input"])["steps"]
    baseline = yaml.safe_load(path.read_text())["steps"]
    presets = yaml.safe_load(uploader["HARDWARE_PATH"].read_text())["mirror_hardwares"]
    uploader["expand_steps"](baseline, presets)
    assert [s for s in steps if s.get("key") not in expected] == baseline
    jobs = {s["key"]: s for s in steps if "key" in s}
    assert len(steps) == len(baseline) + len(expected)
    assert jobs.keys() & {CUDA, NPU} == expected
    assert "wait" in steps[-2]
    for key in expected:
        job = jobs[key]
        prefix = "upload-npu-" if key == NPU else "upload-"
        ready, merge = jobs[prefix + "ready-pipeline"], jobs[prefix + "merge-pipeline"]
        condition = f"({ready['if']}) && !({merge['if']})"
        if key == NPU:
            condition += f" && !({jobs['upload-npu-nightly-pipeline']['if']})"
        assert job["if"] == condition
        assert job["depends_on"] == ("npu-image-build" if key == NPU else "cuda-image-build")
        assert job["agents"]["queue"] == ("ascend-a2b3" if key == NPU else "l4-k8s")
        assert "job_diagnostics.py" in job["command"] and "monitor_cpu.py" in job["command"]
        if key == CUDA:
            assert "test_onerec_scheduler_gpu.py" in job["command"]
            assert "results/onerec-v1-scheduler/**/*.json" in job["artifact_paths"]
            assert "VLLM_CI_HF_TOKEN" in job["command"]
        else:
            assert "bash tools/ci/run_native_npu_tests.sh merge" in job["command"]


def test_image_labels_match_platform() -> None:
    steps = yaml.safe_load((BUILDKITE / "ci-steps.yml").read_text())["steps"]
    jobs = {step["key"]: step for step in steps if "key" in step}
    # Manual H100 calibration can run without a PR on a non-main branch.
    calibration = 'build.env("VLLM_GR_CALIBRATE_H100") == "1"'
    assert jobs["cuda-image-build"]["if"].startswith(f"{calibration} || ")
    assert "VLLM_GR_CALIBRATE_H100" not in jobs["npu-image-build"]["if"]
    for platform, suffix in (("cuda", ""), ("npu", "-npu")):
        condition = jobs[f"{platform}-image-build"]["if"]
        assert set(re.findall(r'labels includes "([^"]+)"', condition)) == {
            f"ready{suffix}",
            f"merge-test{suffix}",
            "nightly-test",
        }


@pytest.mark.parametrize(  # type: ignore[misc]
    ("labels", "expected"),
    [
        ({"ready"}, {CUDA}),
        ({"ready-npu"}, {NPU}),
        ({"ready", "ready-npu"}, {CUDA, NPU}),
        ({"ready", "ready-npu", "nightly-test"}, {CUDA}),
        ({"ready", "merge-test"}, set()),
        ({"ready-npu", "merge-test-npu"}, set()),
        ({"ready", "merge-test-npu"}, {CUDA}),
        ({"ready-npu", "merge-test"}, {NPU}),
        ({"nightly-test"}, set()),
    ],
)
def test_ready_e2e_labels(uploader: dict[str, Any], labels: set[str], expected: set[str]) -> None:
    steps = yaml.safe_load((BUILDKITE / "ci-steps.yml").read_text())["steps"]
    uploader["add_ready_e2e"](steps, {"cuda", "npu"})
    jobs = {step["key"]: step for step in steps if "key" in step}
    # For a non-draft PR into main, each upload predicate reduces to its label.
    predicates = {
        jobs["upload-ready-pipeline"]["if"]: "ready",
        jobs["upload-merge-pipeline"]["if"]: "merge-test",
        jobs["upload-npu-ready-pipeline"]["if"]: "ready-npu",
        jobs["upload-npu-merge-pipeline"]["if"]: "merge-test-npu",
        jobs["upload-npu-nightly-pipeline"]["if"]: "nightly-test",
    }
    enabled = set()
    for key in (CUDA, NPU):
        condition = jobs[key]["if"]
        for predicate, label in predicates.items():
            assert re.findall(r'labels includes "([^"]+)"', predicate) == [label]
            condition = condition.replace(f"({predicate})", str(label in labels))
        terms = condition.split(" && ")
        assert set(terms) <= {"True", "False", "!True", "!False"}
        if all(term in {"True", "!False"} for term in terms):
            enabled.add(key)
    assert enabled == expected


def _npu_pytest_args(labels: str, phase: str) -> list[str]:
    bash = os.environ.get("TEST_BASH") or (
        "C:/Program Files/Git/bin/bash.exe" if sys.platform == "win32" else "bash"
    )
    if not shutil.which(bash):
        pytest.skip("Bash is required for the native runner")
    # Capture the first pytest invocation before device tests or model loading.
    probe = """
    python3() { if [[ $1 == -m && $2 == pytest ]]; then printf '%s\\n' "$@"; exit 0; fi; }
    source tools/ci/run_native_npu_tests.sh "$1"
    """
    return subprocess.check_output(
        [bash, "-c", probe, "probe", phase],
        cwd=REPO_ROOT,
        env={**os.environ, "BUILDKITE_PULL_REQUEST_LABELS": labels, "ONEREC_MODEL": "."},
        text=True,
    ).splitlines()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("labels", "host_phase"),
    [
        ("ready-npu", "ready"),
        ("other, ready-npu", "ready"),
        ("rea dy, merge-test-npu", "merge"),
        ("merge-test-npu", "merge"),
        ("merge-test-npu,ready-npu", "ready"),
        ("ready-npu,ready", None),
        ("ready-npu, ready", None),
        ("merge-test,merge-test-npu", None),
        ("ready-npu,merge-test", None),
    ],
)
def test_ascend_host_contracts(labels: str, host_phase: str | None) -> None:
    for phase in ("ready", "merge"):
        args = _npu_pytest_args(labels, phase)
        # Ready also selects the terminal module separately for L2 device tests.
        marker = args[args.index("-m", 1) + 1]
        assert (marker == "l1 and cpu_test") == (phase == host_phase)
        if phase == host_phase:
            assert args.count("tests/platforms/test_ascend_startup_plan.py") == 1
            assert args.count("tests/v1/worker/test_ascend_v2_terminal_npu.py") == 1
            for node in (*ASCEND_RUNTIME_CASES, ASCEND_CLEANUP):
                assert args.count(node) + args.count(node.split("::")[0]) == 1


def test_ascend_runtime_cases_collect_as_l1() -> None:
    # Collect the real host command once after verifying all three routes use it.
    args = _npu_pytest_args("ready-npu", "ready")
    assert args == _npu_pytest_args("merge-test-npu", "merge")
    assert args == _npu_pytest_args("merge-test-npu,ready-npu", "ready")
    pytest.importorskip("vllm")
    collected = subprocess.check_output(
        [sys.executable, *args, "--collect-only", "-qqq"],
        cwd=REPO_ROOT,
        text=True,
    ).splitlines()
    for node in ASCEND_RUNTIME_CASES:
        assert collected.count(node) == 1
    cleanup = [node for node in collected if node.startswith(ASCEND_CLEANUP + "[")]
    assert len(cleanup) == len(set(cleanup)) == 7


def test_unavailable_diff_preserves_both_platforms(uploader: dict[str, Any]) -> None:
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("git", 60)):
        assert uploader["select_ci_steps"]() == {"cuda", "npu"}


def test_schema_checks_reused_job_keys(tmp_path: Path) -> None:
    shutil.copytree(BUILDKITE, tmp_path / ".buildkite")
    path = tmp_path / ".buildkite/test-npu-merge.yml"
    path.write_text(path.read_text().replace("l3-npu-e2e", "renamed"))
    assert any("l3-npu-e2e" in error for error in validate(tmp_path))
