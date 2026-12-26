# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Keep device and model selection outside shared scheduling and worker lifecycles."""

import ast
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_ROOT = Path(__file__).resolve().parents[2] / "vllm_gr"


_VENDORS = {"cuda", "npu", "ascend", "musa", "mlu", "rocm"}
_SELECTORS = {
    "npu_decode_execution",
    "cuda_backend",
    "model_type",
    "qwen3",
    "qwen3_moe",
    "onerec",
    "is_cuda",
    "is_npu",
}


def test_shared_runtime_does_not_select_models_or_devices() -> None:
    runtime = _ROOT / "v1"
    paths = [*(runtime / "engine").rglob("*.py"), *(runtime / "core").rglob("*.py")]
    paths.extend(
        runtime / "worker" / f"{name}.py"
        for name in (
            "runner",
            "model_runner_patch",
            "hot_update",
            "readiness",
            "prefill_graph_common",
        )
    )
    violations = []
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(alias.name for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.Attribute):
                names = [node.attr.lower()]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names = [node.value.lower()]
            else:
                continue
            for name in names:
                if (
                    _VENDORS.intersection(name.split("."))
                    or name in _SELECTORS
                    or name.startswith("vllm.model_executor.models.")
                ):
                    line = getattr(node, "lineno", 0)
                    violations.append(f"{path.relative_to(_ROOT)}:{line}: {name}")
    assert not violations, violations


def test_model_features_do_not_name_backends() -> None:
    from vllm_gr.models import ModelFeatures, ProjectionCapabilities

    for features in (ModelFeatures, ProjectionCapabilities):
        for field in features._fields:
            assert field.split("_")[0] not in _VENDORS


def test_native_ascend_backend_does_not_import_gr_adapter() -> None:
    backend = _ROOT / "platforms" / "npu" / "backend"
    adapter = "vllm_gr.platforms.npu.gr"
    violations = []
    for path in backend.rglob("*.py"):
        package = ".".join(path.parent.relative_to(_ROOT.parent).parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                names = [f"{base}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                if name == adapter or name.startswith(adapter + "."):
                    violations.append(f"{path.relative_to(_ROOT)}:{node.lineno}: {name}")
    assert not violations, violations


def test_native_ascend_runners_import_without_gr_adapter() -> None:
    # A fresh interpreter avoids reusing modules imported by earlier tests.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["vllm_gr.platforms.npu.gr"] = None
from vllm_gr.platforms.npu.backend.worker import model_runner, async_output
from vllm_gr.platforms.npu.backend.beam import runner
""",
        ],
        check=True,
    )


def test_native_ascend_owns_model_admission() -> None:
    import torch

    from vllm_gr.platforms.npu.backend.worker.model_runner import AscendModelRunner

    model = SimpleNamespace(hf_config=SimpleNamespace(), quantization=None, dtype=torch.bfloat16)
    config: Any = SimpleNamespace(model_config=model)
    runner = AscendModelRunner(config, torch.device("cpu"))
    for name in ("qwen3", "qwen3_moe"):
        model.hf_config.model_type = name
        runner._validate_model()
    model.hf_config.model_type = "unknown"
    with pytest.raises(NotImplementedError):
        runner._validate_model()
    model.hf_config.model_type = "qwen3"
    model.quantization = "awq"
    with pytest.raises(NotImplementedError):
        runner._validate_model()
