# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import deque
from pathlib import Path
from textwrap import dedent
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.helpers.paths import REPO_ROOT
from tools.mlu import probe_gr_startup as probe

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_SCHEDULER = "vllm.v1.core.sched.async_scheduler.AsyncScheduler"
_BATCH_QUEUE_STEP = "vllm.v1.engine.core.EngineCore.step_with_batch_queue"


@pytest.fixture  # type: ignore[misc]
def startup_engine(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    engine = Mock()
    engine.collective_rpc.return_value = (
        {
            "worker": probe._NATIVE_WORKER,
            "runner": probe._NATIVE_RUNNER,
            "platform": probe._NATIVE_PLATFORM,
            "device": "mlu:2",
            "pid": os.getpid() + 1,
            "start_method": "spawn",
            "batch_queue_capacity": 2,
            "core_batch_queue_method": _BATCH_QUEUE_STEP,
            "live_batch_queue_step": _BATCH_QUEUE_STEP,
            "live_batch_queue_maxlen": 2,
            "live_batch_queue_size": 2,
            "resolved_scheduler": _SCHEDULER,
            "live_scheduler": _SCHEDULER,
            "attention": ["native attention"],
        },
    )
    engine.generate.return_value = [
        SimpleNamespace(
            outputs=[
                SimpleNamespace(token_ids=[1, 2, 3], finish_reason="length", cumulative_logprob=-1)
            ]
        )
    ]
    llm = Mock(return_value=engine)
    runtime = ModuleType("vllm")
    vars(runtime).update(LLM=llm, SamplingParams=Mock())
    monkeypatch.setitem(sys.modules, "vllm", runtime)
    return engine, llm


def test_startup_probe_reports_the_actual_mlu_worker(
    tmp_path: Path, startup_engine: tuple[Mock, Mock]
) -> None:
    engine, llm = startup_engine
    report = probe.run_engine(tmp_path, "prompt", use_gr_worker=False)
    assert report["device"] == "mlu:2"
    assert report["token_ids"] == [1, 2, 3]
    assert llm.call_args.kwargs["worker_extension_cls"] == (
        "tools.mlu.probe_gr_startup.P1ProbeExtension"
    )
    assert report["live_batch_queue_maxlen"] == report["live_batch_queue_size"] == 2
    assert report["live_scheduler"] == _SCHEDULER
    engine.llm_engine.engine_core.shutdown.assert_called_once_with(timeout=20)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("field", "value", "message"),
    [
        ("live_batch_queue_maxlen", 1, "live two-slot BatchQueue"),
        ("live_batch_queue_maxlen", None, "live two-slot BatchQueue"),
        ("live_batch_queue_size", 1, "live two-slot BatchQueue"),
        ("live_scheduler", "other.Scheduler", "Unexpected live_scheduler"),
        ("live_batch_queue_step", "other.step", "Unexpected live BatchQueue step"),
    ],
)
def test_startup_probe_rejects_mismatched_live_core(
    tmp_path: Path,
    startup_engine: tuple[Mock, Mock],
    field: str,
    value: str | int | None,
    message: str,
) -> None:
    engine, _ = startup_engine
    engine.collective_rpc.return_value[0][field] = value

    with pytest.raises(RuntimeError, match=message):
        probe.run_engine(tmp_path, "prompt", use_gr_worker=False)

    engine.generate.assert_not_called()
    engine.llm_engine.engine_core.shutdown.assert_called_once_with(timeout=20)


def test_batch_queue_observer_reads_live_core(monkeypatch: pytest.MonkeyPatch) -> None:
    class EngineCore:
        batch_queue = None
        batch_queue_size = 2
        scheduler = object()

        def step_with_batch_queue(self) -> None:
            pass

        step_fn = step_with_batch_queue

        def invoke_worker(self) -> dict[str, str | int | None]:
            report: dict[str, str | int | None] = probe.observe_batch_queue()
            return report

    runtime = ModuleType("vllm.v1.engine.core")
    vars(runtime)["EngineCore"] = EngineCore
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)

    core = EngineCore()
    assert core.invoke_worker()["live_batch_queue_maxlen"] is None
    monkeypatch.setattr(core, "batch_queue", deque(maxlen=1))
    report = core.invoke_worker()
    assert report["live_batch_queue_maxlen"] == 1
    assert report["live_batch_queue_size"] == 2
    assert report["live_scheduler"] == "builtins.object"
    with pytest.raises(RuntimeError, match="same Python stack as the live EngineCore"):
        probe.observe_batch_queue()


def test_direct_startup_probe_uses_staged_script_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "__spec__", None)
    monkeypatch.setattr(probe, "__name__", "__main__")
    monkeypatch.setattr(probe, "__file__", "/tmp/staged_probe.py")
    assert probe._worker_extension_path() == "staged_probe.P1ProbeExtension"


def test_startup_probe_preserves_generation_error_when_shutdown_fails(
    tmp_path: Path, startup_engine: tuple[Mock, Mock]
) -> None:
    engine, _ = startup_engine
    engine.generate.side_effect = RuntimeError("original generation failure")
    engine.llm_engine.engine_core.shutdown.side_effect = RuntimeError("secondary shutdown error")

    with pytest.raises(RuntimeError, match="original generation failure"):
        probe.run_engine(tmp_path, "prompt", use_gr_worker=False)

    engine.collective_rpc.assert_called_once_with("p1_observe_worker", timeout=30)
    engine.llm_engine.engine_core.shutdown.assert_called_once_with(timeout=20)


def test_startup_probe_keeps_native_diagnostics_off_stdout(tmp_path: Path) -> None:
    wrapper = dedent(
        r"""
        import ctypes
        import os
        import subprocess
        import sys

        from tools.mlu import probe_gr_startup

        def run(model, prompt, image_digest):
            os.write(1, b"runtime import\n")
            subprocess.run(
                [sys.executable, "-c", "import os; os.write(1, b'child worker\\n')"],
                check=True,
            )
            ctypes.CDLL(None).puts(b"native shutdown")
            return {"status": "passed", "image_digest": image_digest}

        probe_gr_startup.run = run
        probe_gr_startup.main()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", wrapper, "--model", str(tmp_path), "--image-digest", "test"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    (report,) = result.stdout.splitlines()
    assert json.loads(report) == {"status": "passed", "image_digest": "test"}
    for diagnostic in ("runtime import", "child worker", "native shutdown"):
        assert diagnostic in result.stderr


@pytest.fixture  # type: ignore[misc]
def smoke_wheel_site(tmp_path: Path) -> Path:
    site = tmp_path / "site-packages"
    module_files = (
        "vllm_gr/__init__.py",
        "vllm_gr/platforms/__init__.py",
        "vllm_gr/platforms/mlu/__init__.py",
        "vllm_gr/platforms/mlu/platform.py",
    )
    for name in module_files:
        module = site / name
        module.parent.mkdir(parents=True, exist_ok=True)
        module.touch()

    dist_info = site / "vllm_gr-0.34.0+mlu.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: vllm-gr\nVersion: 0.34.0+mlu\n")
    (dist_info / "WHEEL").write_text("Wheel-Version: 1.0\n")
    (dist_info / "RECORD").write_text("".join(f"{name},,\n" for name in module_files))
    return site


def test_startup_origin_only_reports_both_wheel_modules(
    tmp_path: Path, smoke_wheel_site: Path
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools/mlu/probe_gr_startup.py"),
            "--installed-origin-only",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(smoke_wheel_site)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "status": "passed",
        "package_origins": {
            "vllm-gr": str((smoke_wheel_site / "vllm_gr/__init__.py").resolve()),
            "mlu_platform": str((smoke_wheel_site / "vllm_gr/platforms/mlu/platform.py").resolve()),
        },
    }


@pytest.mark.parametrize("width", ["04", "+4", "8"])  # type: ignore[misc]
def test_release_smoke_rejects_invalid_width_before_setup(tmp_path: Path, width: str) -> None:
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    commands = tmp_path / "commands"
    for name in ("python3", "mkdir", "mktemp", "vllm"):
        executable = binary_dir / name
        executable.write_text('#!/bin/sh\nprintf "%s\\n" "$0" >> "$MLU_TEST_COMMANDS"\nexit 99\n')
        executable.chmod(0o755)
    reports = tmp_path / "reports"
    result = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "tools/mlu/run_release_smoke.sh"),
            "onerec",
            str(tmp_path),
            width,
            str(reports),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{binary_dir}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
            "MLU_TEST_COMMANDS": str(commands),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "WIDTH must be one of 1, 4, 32, or 128" in result.stderr
    assert not commands.exists()
    assert not reports.exists()


def test_release_smoke_rejects_python_optimization_before_running_probes(tmp_path: Path) -> None:
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    (binary_dir / "python3").symlink_to(sys.executable)
    reports = tmp_path / "reports"
    result = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "tools/mlu/run_release_smoke.sh"),
            "onerec",
            str(tmp_path),
            "4",
            str(reports),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{binary_dir}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
            "PYTHONOPTIMIZE": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Unset PYTHONOPTIMIZE" in result.stderr
    assert not reports.exists()


@pytest.mark.parametrize("mode", ["combined", "decode"])  # type: ignore[misc]
@pytest.mark.parametrize("shadow_mlu_platform", [False, True])  # type: ignore[misc]
def test_graph_release_smoke_rejects_checkout_imports(
    tmp_path: Path, smoke_wheel_site: Path, mode: str, shadow_mlu_platform: bool
) -> None:
    checkout = tmp_path / "checkout"
    if shadow_mlu_platform:
        # Keep the wheel's top-level package but redirect only the platform import.
        shadow_module = checkout / "vllm_gr/platforms/mlu/platform.py"
        mlu_package = smoke_wheel_site / "vllm_gr/platforms/mlu"
        (mlu_package / "__init__.py").write_text(
            f"__path__.insert(0, {str(shadow_module.parent)!r})\n"
        )
    else:
        shadow_module = checkout / "vllm_gr/__init__.py"
    shadow_module.parent.mkdir(parents=True)
    shadow_module.touch()

    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    (binary_dir / "python3").symlink_to(sys.executable)
    reports = tmp_path / "reports"
    result = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "tools/mlu/run_release_smoke.sh"),
            "onerec",
            str(tmp_path),
            "4",
            str(reports),
        ],
        cwd=checkout,
        env={
            **os.environ,
            "PATH": f"{binary_dir}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
            "PYTHONPATH": os.pathsep.join((str(checkout), str(smoke_wheel_site))),
            "MLU_SMOKE_GRAPH_MODE": mode,
            "MLU_SMOKE_PAGED_DECODE": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert f"vllm-gr imported from {shadow_module.resolve()}, expected " in result.stderr
    (run,) = reports.iterdir()
    assert (run / "installed_origin.log").is_file()
    for name in ("environment.log", "offline.log", "http.log", "lifecycle.log", "summary.json"):
        assert not (run / name).exists()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("width", "paged", "automatic", "logged_mode", "logged_workspace", "success"),
    [
        pytest.param(4, True, False, "paged", None, True, id="explicit-kv"),
        pytest.param(4, True, True, "paged", 2048, True, id="paged-reservation"),
        pytest.param(4, True, True, "paged", None, False, id="missing-reservation"),
        pytest.param(4, True, True, "paged", 0, False, id="zero-reservation"),
        pytest.param(4, True, True, "paged", 4096, False, id="wrong-size"),
        pytest.param(4, False, True, "split", 2048, True, id="split-w4"),
        pytest.param(32, False, True, "split", 2048, True, id="split-w32"),
        pytest.param(128, False, True, "split", 2048, True, id="split-w128"),
        pytest.param(32, False, True, "paged", 2048, False, id="wrong-mode"),
    ],
)
def test_release_smoke_validates_automatic_workspace_reservation(
    tmp_path: Path,
    smoke_wheel_site: Path,
    width: int,
    paged: bool,
    automatic: bool,
    logged_mode: str,
    logged_workspace: int | None,
    success: bool,
) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("run_release_smoke.sh", "probe_gr_startup.py"):
        (tools / name).write_bytes((REPO_ROOT / "tools/mlu" / name).read_bytes())

    # Exercise the real launcher and wheel-origin check without importing the
    # native vLLM runtime or starting a model.
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    (binary_dir / "python3").symlink_to(sys.executable)
    vllm = binary_dir / "vllm"
    vllm.write_text("#!/bin/sh\nexit 0\n")
    vllm.chmod(0o755)
    for name in ("vllm", "vllm-mlu", "torch", "torch-mlu", "torch-mlu-ops"):
        dist = smoke_wheel_site / f"{name.replace('-', '_')}-1.0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n")

    offline = {
        "status": "passed",
        "native_reference": None,
        "artifact_digest": "test-catalog",
        "tokenizer_digest": "test-tokenizer",
        "requests": [{"trace": {"device_memory": {"private_kv_bytes": 2048}}}],
    }
    offline_script = f"print({json.dumps(offline)!r})\n"
    if logged_workspace is not None:
        marker = (
            f"INFO Worker Reserved {logged_workspace} bytes from native KV memory "
            f"for {logged_mode} Beam Decode"
        )
        offline_script = f"print({marker!r})\n" + offline_script
    if automatic:
        offline_script = (
            "import os\n"
            "assert os.environ.get('MLU_SMOKE_AUTO_KV_BUDGET') == '1'\n"
            "assert os.environ.get('VLLM_ENABLE_STARTUP_PLAN') == '0'\n"
            "assert os.environ.get('VLLM_LOGGING_LEVEL') == 'INFO'\n" + offline_script
        )
    (tools / "probe_gr_beam.py").write_text(offline_script)
    for name in ("probe_gr_beam_http.py", "probe_gr_beam_lifecycle.py"):
        (tools / name).write_text('print(\'{"status": "passed"}\')\n')

    catalog = tmp_path / "catalog.json"
    catalog.write_text("[]")
    reports = tmp_path / "reports"
    result = subprocess.run(
        [
            "bash",
            str(tools / "run_release_smoke.sh"),
            "onerec",
            str(tmp_path),
            str(width),
            str(reports),
            str(catalog),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{binary_dir}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
            "PYTHONPATH": str(smoke_wheel_site),
            "MLU_SMOKE_GRAPH_MODE": "decode" if width == 4 else "eager",
            "MLU_SMOKE_PAGED_DECODE": str(int(paged)),
            "MLU_SMOKE_AUTO_KV_BUDGET": str(int(automatic)),
            "MLU_SMOKE_FUNCTIONAL_ONLY": "0",
            "VLLM_ENABLE_STARTUP_PLAN": "1",
            "VLLM_LOGGING_LEVEL": "ERROR",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    (run,) = reports.iterdir()
    assert (run / "offline.json").is_file(), result.stderr
    summary = run / "summary.json"
    if success:
        assert result.returncode == 0, result.stderr
        report = json.loads(summary.read_text())
        assert report["width"] == width
        assert report["paged_decode"] is paged
        assert report["automatic_kv_budget"] is automatic
        assert report["reserved_workspace_bytes"] == logged_workspace
    else:
        assert result.returncode != 0
        assert "workspace" in result.stderr.lower(), result.stderr
        assert not summary.exists()
