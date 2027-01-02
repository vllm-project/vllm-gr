# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the timing launcher's Beam probe across checkout layouts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
INSTRUMENTATION = REPO_ROOT / "tools" / "AB_Tests" / "instrumentation"


@pytest.mark.parametrize(  # type: ignore[misc]
    "scenario",
    [
        "legacy-parent-absent",
        "dependency-absent",
        "preloaded-runner",
        "native-ascend",
        "native-ascend-flat",
        "native-ascend-flat-reused",
        "native-ascend-missing-dependency",
    ],
)
def test_beam_worker_decision_probe(tmp_path: Path, scenario: str) -> None:
    checkout = tmp_path / "checkout"
    files = {
        "vllm/__init__.py": "",
        "vllm_gr/__init__.py": "",
        "vllm_gr/v1/__init__.py": "",
        "vllm_gr/v1/beam/__init__.py": "",
        "vllm_gr/v1/beam/beam_decision.py": (
            "def run_beam_decision_candidates():\n    return 'legacy'\n"
        ),
    }
    invoke = (
        "import sitecustomize\n"
        "from vllm_gr.v1.beam.beam_decision import run_beam_decision_candidates\n"
        "assert run_beam_decision_candidates() == 'legacy'\n"
    )
    native = scenario.startswith("native-ascend")
    broken = scenario == "native-ascend-missing-dependency"
    if scenario == "preloaded-runner":
        files["vllm_gr/v1/worker/__init__.py"] = ""
        files["vllm_gr/v1/worker/npu/__init__.py"] = ""
        files["vllm_gr/v1/worker/npu/beam_decision.py"] = files.pop(
            "vllm_gr/v1/beam/beam_decision.py"
        )
        files["vllm_gr/v1/worker/npu/npu_beam_stage_runner.py"] = (
            "from .beam_decision import run_beam_decision_candidates\n"
        )
        invoke = (
            "from vllm_gr.v1.worker.npu import npu_beam_stage_runner as runner\n"
            "import sitecustomize\n"
            "assert runner.run_beam_decision_candidates() == 'legacy'\n"
        )
    elif native:
        files["vllm_gr/platforms/__init__.py"] = "def npu_platform_plugin(): return 'native'\n"
        files["vllm_gr/platforms/npu/__init__.py"] = ""
        flat = scenario.startswith("native-ascend-flat")
        if scenario == "native-ascend-flat-reused":
            # Switching back to the flat checkout can leave namespace packages behind.
            for package in ("beam", "worker"):
                (checkout / "vllm_gr/platforms/npu/backend" / package / "__pycache__").mkdir(
                    parents=True
                )
        beam = "beam_runner" if flat else "gr.beam.runner"
        model = (
            "vllm_gr.platforms.npu.model_runner"
            if flat
            else "vllm_ascend_native.worker.model_runner"
        )
        files[f"vllm_gr/platforms/npu/{beam.replace('.', '/')}.py"] = (
            "def advance_beams(): return 'gather'\ndef select_xllm_beams(): return 'xllm'\n"
        )
        model_path = f"{model.replace('.', '/')}.py"
        files[model_path] = f"""
from types import SimpleNamespace
import vllm_gr.platforms.npu.{beam} as beam_runner

class AscendModelRunner:
    def execute_model(self, scheduler_output):
        stage = scheduler_output.gr_stage_metadata['session']
        self.beam_execution = SimpleNamespace(pending=(stage, None, None, False))
    def sample_tokens(self, fused):
        self.beam_execution.pending = None
        return beam_runner.select_xllm_beams() if fused else beam_runner.advance_beams()
    def shutdown(self): pass
"""
        invoke = f"""
import sitecustomize, sys
from types import SimpleNamespace
from {model} import AscendModelRunner
assert 'vllm_gr.v1.beam.beam_decision' not in sys.modules
runner = AscendModelRunner()
for kind, fused in [('prefill', False), ('decode', False), ('decode', True)]:
    runner.execute_model(SimpleNamespace(gr_stage_metadata={{'session': SimpleNamespace(kind=kind)}}))
    assert runner.sample_tokens(fused) == ('xllm' if fused else 'gather')
runner.shutdown()
"""
        if broken:
            files[model_path] = "import missing_timing_probe_dependency\n"
            invoke = "import sitecustomize\n"
    elif scenario == "dependency-absent":
        files["vllm_gr/v1/beam/decision.py"] = "import missing_timing_probe_dependency\n"
    for name, source in files.items():
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    output = tmp_path / "timing"
    completed = subprocess.run(
        [
            sys.executable,
            "-S",  # Skip installed .pth hooks in this synthetic runtime.
            "-c",
            f"from os import getpid\n{invoke}print(getpid())\n",
        ],
        cwd=tmp_path,
        env={
            "PYTHONPATH": os.pathsep.join((str(checkout), str(INSTRUMENTATION))),
            "VLLM_GR_LIGHTWEIGHT_TIMING": "1",
            "VLLM_GR_LIGHTWEIGHT_TIMING_DIR": str(output),
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if broken:
        assert completed.returncode != 0
        assert (
            "ModuleNotFoundError: No module named 'missing_timing_probe_dependency'"
            in completed.stderr
        )
        return
    assert completed.returncode == 0, completed.stderr
    assert not completed.stderr
    receipt = output / f"cpu-timing-{int(completed.stdout)}.json"
    if scenario == "dependency-absent":
        assert not receipt.exists()
    else:
        timing = json.loads(receipt.read_text(encoding="utf-8"))
        if native:
            for name in ("execute_model", "sample_tokens", "beam_worker_decision"):
                assert timing["metrics"][name]["count"] == 2
        else:
            assert timing["metrics"]["beam_worker_decision"]["count"] == 1
