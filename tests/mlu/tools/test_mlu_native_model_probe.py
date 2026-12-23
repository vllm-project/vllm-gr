# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

PROBE_MODULE = "tools.mlu.probe_native_model"
PROBE_PATH = REPO_ROOT / "tools" / "mlu" / "probe_native_model.py"


@pytest.fixture  # type: ignore[misc]
def native_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Mock, Mock]:
    config = {
        "hidden_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 3,
        "vocab_size": 64,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    engine = Mock()
    engine.get_tokenizer.return_value.encode.return_value = [1, 2, 3]
    engine.collective_rpc.side_effect = [
        (
            {
                "device": "mlu:2",
                "embedding_device": "mlu:2",
                "embedding_dtype": "torch.bfloat16",
            },
        ),
        ({"logits": [{"shape": [1, 64], "device": "mlu:2"}] * 6},),
    ]
    engine.generate.side_effect = [
        [SimpleNamespace(num_cached_tokens=hits, outputs=[SimpleNamespace(token_ids=[4, 5, 6])])]
        for hits in (None, 16)
    ]
    llm = Mock(return_value=engine)
    runtime = ModuleType("vllm")
    setattr(runtime, "LLM", llm)
    setattr(runtime, "SamplingParams", Mock())
    monkeypatch.setitem(sys.modules, "vllm", runtime)
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    return tmp_path, engine, llm


def test_mlu_probe_resolves_worker_extension_and_reports_native_geometry(
    native_probe: tuple[Path, Mock, Mock],
) -> None:
    model, engine, llm = native_probe
    report = runpy.run_module(PROBE_MODULE)["run"](model, "onerec", "test-revision")

    assert (
        llm.call_args.kwargs["worker_extension_cls"] == f"{PROBE_MODULE}.NativeModelProbeExtension"
    )
    assert all(report["checks"].values())
    assert report["geometry"]["head_dim"] == 32
    assert report["samples"][0]["cached_tokens"] is None
    engine.llm_engine.engine_core.shutdown.assert_called_once_with(timeout=20)


@pytest.mark.parametrize("mode", ("module", "script"))  # type: ignore[misc]
def test_mlu_probe_cli_keeps_native_diagnostics_off_report_stdout(
    mode: str,
    native_probe: tuple[Path, Mock, Mock],
) -> None:
    model, _, _ = native_probe
    (model / "vllm.py").write_text(
        dedent(
            r"""
            import ctypes
            import os
            import subprocess
            import sys
            from importlib import import_module
            from types import SimpleNamespace

            os.write(1, b"runtime import\n")
            SamplingParams = SimpleNamespace

            class LLM:
                def __init__(self, *, worker_extension_cls, **kwargs):
                    module, _, name = worker_extension_cls.rpartition(".")
                    getattr(import_module(module), name)
                    os.write(1, f"extension: {worker_extension_cls}\n".encode())
                    subprocess.run(
                        [sys.executable, "-c", "import os; os.write(1, b'child worker\\n')"],
                        check=True,
                    )
                    self._cache_hits = iter((0, 16))
                    self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=self.shutdown))

                def get_tokenizer(self):
                    return SimpleNamespace(
                        apply_chat_template=lambda *args, **kwargs: "prompt",
                        encode=lambda *args, **kwargs: [1, 2, 3],
                    )

                def collective_rpc(self, name, *, timeout):
                    if name == "p0_observe_worker":
                        return (dict(device="mlu:2", embedding_device="mlu:2",
                                     embedding_dtype="torch.bfloat16"),)
                    return ({"logits": [{"shape": [1, 64], "device": "mlu:2"}] * 6},)

                def generate(self, *args, **kwargs):
                    return [SimpleNamespace(
                        num_cached_tokens=next(self._cache_hits),
                        outputs=[SimpleNamespace(token_ids=[4, 5, 6])],
                    )]

                def shutdown(self, *, timeout):
                    ctypes.CDLL(None).puts(b"native shutdown")
            """
        ),
        encoding="utf-8",
    )
    if mode == "module":
        launch_args = ["-m", PROBE_MODULE]
        extension = PROBE_MODULE
    else:
        staged_script = model / "staged_probe.py"
        staged_script.write_bytes(PROBE_PATH.read_bytes())
        launch_args = [str(staged_script)]
        extension = staged_script.stem
    result = subprocess.run(
        [
            sys.executable,
            *launch_args,
            "--model",
            str(model),
            "--profile",
            "onerec",
            "--revision",
            "test",
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(model)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    (record,) = result.stdout.splitlines()
    assert record.startswith("P0_NATIVE_MODEL ")
    report = json.loads(record.removeprefix("P0_NATIVE_MODEL "))
    assert all(report["checks"].values())
    for diagnostic in (
        "runtime import",
        f"extension: {extension}.NativeModelProbeExtension",
        "child worker",
        "native shutdown",
    ):
        assert diagnostic in result.stderr


def test_mlu_probe_preserves_generation_error_when_shutdown_fails(
    native_probe: tuple[Path, Mock, Mock],
) -> None:
    model, engine, _ = native_probe
    engine.generate.side_effect = RuntimeError("original generation failure")
    engine.llm_engine.engine_core.shutdown.side_effect = RuntimeError("secondary shutdown error")

    with pytest.raises(RuntimeError, match="original generation failure"):
        runpy.run_module(PROBE_MODULE)["run"](model, "onerec", "test-revision")

    engine.collective_rpc.assert_called_once_with("p0_observe_worker", timeout=30)
    engine.llm_engine.engine_core.shutdown.assert_called_once_with(timeout=20)
