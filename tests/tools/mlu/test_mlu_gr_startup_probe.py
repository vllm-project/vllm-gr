# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.helpers.paths import REPO_ROOT
from tools.mlu import probe_gr_startup as probe

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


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
            "runner_v2": True,
            "batch_queue_capacity": 2,
            "core_batch_queue_method": probe._NATIVE_BATCH_QUEUE,
            "live_batch_queue_step": probe._NATIVE_BATCH_QUEUE,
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
    engine.llm_engine.engine_core.shutdown.assert_called_once_with(timeout=20)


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
