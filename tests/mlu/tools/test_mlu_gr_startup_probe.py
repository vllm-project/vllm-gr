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
    setattr(runtime, "LLM", llm)
    setattr(runtime, "SamplingParams", Mock())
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
    setattr(runtime, "EngineCore", EngineCore)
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
