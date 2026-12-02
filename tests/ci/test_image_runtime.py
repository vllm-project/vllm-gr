# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Hardware-free regression coverage for the Docker runtime upgrade gate."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT
from tools.ci import check_image_runtime as image
from tools.ci import resolve_runtime as runtime

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("device", ["cuda", "npu"])  # type: ignore[misc]
def test_current_image_declarations_match_package(device: str) -> None:
    expected = runtime.declarations(REPO_ROOT, device)
    assert runtime.docker_runtime(REPO_ROOT, device, expected)["reference"]


@pytest.mark.parametrize(  # type: ignore[misc]
    "reference,valid",
    [
        ("registry:5000/vllm:v0.30.0", True),
        ("registry/vllm:v0.30.0@sha256:" + "a" * 64, True),
        ("registry/vllm:v0.31.0", False),
        ("registry/vllm:latest", False),
        ("registry/vllm@sha256:" + "a" * 64, False),
        ("registry/vllm:v0.30.0@sha256:short", False),
        ("${UNRESOLVED}", False),
    ],
)
def test_image_tag_digest_and_registry_port(tmp_path: Path, reference: str, valid: bool) -> None:
    docker = tmp_path / "docker"
    docker.mkdir()
    path = docker / "Dockerfile.ci"
    path.write_text(f"ARG BASE_IMAGE={reference}\nFROM ${{BASE_IMAGE}}\n")
    if valid:
        assert (
            runtime.docker_runtime(tmp_path, "cuda", {"vllm": "0.30.0"})["reference"] == reference
        )
    else:
        with pytest.raises(ValueError):
            runtime.docker_runtime(tmp_path, "cuda", {"vllm": "0.30.0"})


def test_npu_tag_tracks_ascend_not_vllm(tmp_path: Path) -> None:
    docker = tmp_path / "docker"
    docker.mkdir()
    path = docker / "Dockerfile.npu.ci"
    path.write_text("FROM vendor/ascend:v0.30.0rc2-a5\n")
    assert runtime.docker_runtime(tmp_path, "npu", {"vllm": "0.30.0", "vllm-ascend": "0.30.0rc2"})
    with pytest.raises(ValueError, match="must match"):
        runtime.docker_runtime(tmp_path, "npu", {"vllm-ascend": "0.31.0rc1"})


def test_old_ab_checkout_without_docker_keeps_working(tmp_path: Path) -> None:
    assert runtime.docker_runtime(tmp_path, "cuda", {"vllm": "0.29.0"}) == {}


def test_docker_changes_invalidate_environment_cache(tmp_path: Path) -> None:
    docker = tmp_path / "docker"
    docker.mkdir()
    path = docker / "Dockerfile.ci"
    path.write_text("FROM vendor/vllm:v0.30.0\n")
    before = runtime.source_digest(tmp_path)
    path.write_text("FROM vendor/vllm:v0.30.0@sha256:" + "a" * 64 + "\n")
    assert runtime.source_digest(tmp_path) != before


@pytest.mark.parametrize("changed", ["version", "record_sha256", "device", "docker"])  # type: ignore[misc]
def test_cli_rejects_installed_runtime_or_image_drift(tmp_path: Path, changed: str) -> None:
    record = tmp_path / "record.json"
    observed: dict[str, Any] = {
        "schema": 1,
        "device": "cuda",
        "docker": {"reference": "vendor/vllm:v0.30.0"},
        "packages": {"vllm": {"version": "0.30.0", "record_sha256": "a"}},
    }
    args = ["check", "record", "--device", "cuda", "--record", str(record)]
    with (
        patch.object(image, "inspect_runtime", return_value=observed),
        patch.object(sys, "argv", args),
    ):
        assert image.main() == 0
    if changed in {"version", "record_sha256"}:
        observed["packages"]["vllm"][changed] = "different"
    else:
        observed[changed] = "different"
    args[1] = "verify"
    with (
        patch.object(image, "inspect_runtime", return_value=observed),
        patch.object(sys, "argv", args),
    ):
        assert image.main() == 1


def test_cli_requires_record_and_checks_device_only_when_requested(tmp_path: Path) -> None:
    record = tmp_path / "record.json"
    observed = {"device": "npu"}
    args = ["check", "verify", "--device", "npu", "--record", str(record)]
    with (
        patch.object(image, "inspect_runtime", return_value=observed),
        patch.object(image, "check_device", return_value={}) as check,
        patch.object(sys, "argv", args),
    ):
        assert image.main() == 1
        record.write_text(json.dumps(observed))
        assert image.main() == 0
        check.assert_not_called()
        args.append("--require-device")
        assert image.main() == 0
        check.assert_called_once_with("npu")


def test_metadata_failure_blocks_image_recording() -> None:
    with (
        patch.object(runtime, "inventory", return_value={}),
        pytest.raises(ValueError, match="expected"),
    ):
        image.inspect_runtime(REPO_ROOT, "cuda")


def test_same_version_different_wheel_has_different_identity() -> None:
    class Distribution:
        version = "0.30.0"
        record = "vllm/native.so,sha256=first,1"

        def read_text(self, name: str) -> str:
            assert name == "RECORD"
            return self.record

    dist = Distribution()
    with patch("importlib.metadata.distribution", return_value=dist):
        before = image.fingerprints("cuda")
        dist.record = "vllm/native.so,sha256=second,1"
        assert image.fingerprints("cuda") != before
        dist.record = ""
        with pytest.raises(ValueError, match="RECORD"):
            image.fingerprints("cuda")


@pytest.mark.parametrize("device", ["cuda", "npu"])  # type: ignore[misc]
def test_device_checks_cannot_pass_without_hardware(device: str) -> None:
    from types import SimpleNamespace

    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        npu=SimpleNamespace(is_available=lambda: False),
    )
    modules = {
        "torch": torch,
        "torch_npu": SimpleNamespace(),
        "vllm.platforms": SimpleNamespace(current_platform=SimpleNamespace(device_type="cpu")),
        "vllm_gr.platforms.ascend.environment": SimpleNamespace(
            check_ascend_environment=lambda **kwargs: None
        ),
    }
    with patch("importlib.import_module", side_effect=modules.__getitem__):
        with pytest.raises(ValueError, match="unavailable"):
            image.check_device(device)


def test_all_buildkite_device_steps_get_guard_inside_container() -> None:
    uploader = runpy.run_path(str(REPO_ROOT / ".buildkite/common/scripts/upload_pipeline.py"))
    presets = yaml.safe_load((REPO_ROOT / ".buildkite/common/ci_mirror_hardwares.yml").read_text())[
        "mirror_hardwares"
    ]
    for path in (REPO_ROOT / ".buildkite").glob("test-*.yml"):
        pipeline = yaml.safe_load(path.read_text())
        uploader["expand_steps"](pipeline["steps"], presets)

        def verify(steps: list[dict[str, Any]]) -> None:
            for step in steps:
                if "group" in step:
                    verify(step["steps"])
                else:
                    command = step.get("command", step.get("commands"))
                    assert "check_image_runtime verify" in str(command), path
                    assert "--require-device || exit $?" in str(command), path
                    assert "mirror_hardwares" not in step
                    assert "runtime_device" not in step
                    assert "plugins" in step

        verify(pipeline["steps"])


def test_buildkite_guard_handles_command_lists_and_rejects_missing_device() -> None:
    uploader = runpy.run_path(str(REPO_ROOT / ".buildkite/common/scripts/upload_pipeline.py"))
    steps = [{"mirror_hardwares": "test", "commands": ["echo ready", "pytest tests"]}]
    uploader["expand_steps"](steps, {"test": {"runtime_device": "npu", "agents": {"queue": "npu"}}})
    assert steps[0]["commands"][0].endswith("|| exit $?")
    assert steps[0]["commands"][1:] == ["echo ready", "pytest tests"]
    with pytest.raises(ValueError, match="runtime_device"):
        uploader["expand_steps"]([{"mirror_hardwares": "test", "command": "pytest"}], {"test": {}})


@pytest.mark.parametrize("name", ["Dockerfile.ci", "Dockerfile.npu.ci"])  # type: ignore[misc]
def test_image_build_context_includes_runtime_gate(name: str) -> None:
    rules = (REPO_ROOT / "docker" / (name + ".dockerignore")).read_text().splitlines()
    for path in (
        "tools/ci/resolve_runtime.py",
        "tools/ci/check_image_runtime.py",
        "docker/" + name,
    ):
        assert "!" + path in rules
    source = (REPO_ROOT / "docker" / name).read_text()
    assert "record --device" in source
    assert '--base-image "${BASE_IMAGE}"' in source
    assert source.index(" record --device") < source.index(" verify --device")


def test_build_argument_cannot_silently_override_image(tmp_path: Path) -> None:
    record = tmp_path / "record.json"
    args = [
        "check",
        "record",
        "--device",
        "cuda",
        "--record",
        str(record),
        "--base-image",
        "other:v0.30.0",
    ]
    observed = {"docker": {"reference": "expected:v0.30.0"}}
    with (
        patch.object(image, "inspect_runtime", return_value=observed),
        patch.object(sys, "argv", args),
    ):
        assert image.main() == 1
    assert not record.exists()


@pytest.mark.parametrize("exit_code", [0, 17])  # type: ignore[misc]
def test_failed_preflight_prevents_workload_execution(exit_code: int) -> None:
    import os
    import shutil
    import subprocess

    bash = os.environ.get("TEST_BASH") or shutil.which("bash")
    assert bash is not None
    uploader = runpy.run_path(str(REPO_ROOT / ".buildkite/common/scripts/upload_pipeline.py"))
    steps = [{"mirror_hardwares": "test", "command": "printf workload-ran"}]
    uploader["expand_steps"](steps, {"test": {"runtime_device": "cuda"}})
    result = subprocess.run(
        [bash, "-c", f"python3() {{ return {exit_code}; }};\n" + steps[0]["command"]],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == exit_code
    assert ("workload-ran" in result.stdout) is (exit_code == 0)


@pytest.mark.parametrize("device,version", [("cuda", "0.31.0"), ("npu", "0.31.0rc1")])  # type: ignore[misc]
def test_coordinated_future_upgrade_needs_no_checker_version_edit(
    tmp_path: Path, device: str, version: str
) -> None:
    docker = tmp_path / "docker"
    docker.mkdir()
    name = "Dockerfile.ci" if device == "cuda" else "Dockerfile.npu.ci"
    (docker / name).write_text(f"ARG BASE_IMAGE=vendor/runtime:v{version}\nFROM ${{BASE_IMAGE}}\n")
    package = "vllm" if device == "cuda" else "vllm-ascend"
    assert runtime.docker_runtime(tmp_path, device, {package: version})


@pytest.mark.parametrize("device", ["cuda", "npu"])  # type: ignore[misc]
def test_device_verification_loads_platform_native_extensions(device: str) -> None:
    from types import SimpleNamespace

    modules = {
        name: SimpleNamespace(__file__=f"/runtime/{name}.py")
        for name in (
            "vllm",
            "vllm_gr",
            "torch",
            "triton",
            "torch_npu",
            "custom_ops_lib",
            "vllm._C_stable_libtorch",
        )
    }
    modules["torch"].cuda = SimpleNamespace(is_available=lambda: True)
    modules["torch"].npu = SimpleNamespace(is_available=lambda: True)
    modules["vllm.platforms"] = SimpleNamespace(
        current_platform=SimpleNamespace(device_type=device)
    )
    with patch("importlib.import_module", side_effect=modules.__getitem__) as imports:
        if device == "npu":
            modules["vllm_gr.platforms.ascend.environment"] = SimpleNamespace(
                check_ascend_environment=lambda **kwargs: None
            )
        origins = image.check_device(device)
    assert set(origins) == {"vllm", "vllm_gr", "torch", "triton"}
    native = "custom_ops_lib" if device == "npu" else "vllm._C_stable_libtorch"
    assert native in [call.args[0] for call in imports.call_args_list]
