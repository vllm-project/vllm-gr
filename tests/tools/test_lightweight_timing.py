# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the timing launcher's Beam probe across checkout layouts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
INSTRUMENTATION = Path(__file__).resolve().parents[2] / "tools" / "AB_Tests" / "instrumentation"


@pytest.mark.parametrize("layout", ["legacy", "v2", "missing", "broken"])  # type: ignore[misc]
def test_beam_worker_decision_probe(tmp_path: Path, layout: str) -> None:
    checkout = tmp_path / "checkout"
    files = {
        "vllm/__init__.py": "",
        "vllm_gr/__init__.py": "",
        "vllm_gr/v1/__init__.py": "",
        "vllm_gr/v1/beam/__init__.py": "",
        "vllm_gr/v1/worker/__init__.py": "",
    }
    decision_call = ""
    if layout in ("legacy", "broken"):
        files["vllm_gr/v1/beam/beam_decision.py"] = (
            "def run_beam_decision_candidates():\n    return 'legacy'\n"
        )
        decision_call = (
            "from vllm_gr.v1.beam.beam_decision import run_beam_decision_candidates\n"
            "assert run_beam_decision_candidates() == 'legacy'\n"
        )
    if layout == "v2":
        files["vllm_gr/v1/worker/npu/v2/beam_runner.py"] = "def advance_beams():\n    return 'v2'\n"
        decision_call = (
            "from vllm_gr.v1.worker.npu.v2.beam_runner import advance_beams\n"
            "assert advance_beams() == 'v2'\n"
        )
    if layout == "broken":
        files["vllm_gr/v1/worker/npu/v2/beam_runner.py"] = (
            "import missing_timing_probe_dependency\n"
        )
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
            "from os import getpid\n"
            "import sitecustomize\n"
            "from vllm_gr_lightweight_timing import install\n"
            "install()\n" + decision_call + "print(getpid())\n",
        ],
        cwd=tmp_path,
        env={
            "PYTHONPATH": os.pathsep.join((str(checkout), str(INSTRUMENTATION))),
            "VLLM_GR_LIGHTWEIGHT_TIMING": "1",
            "VLLM_GR_LIGHTWEIGHT_TIMING_DIR": str(output),
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    receipt = output / f"cpu-timing-{int(completed.stdout)}.json"
    if layout in ("missing", "broken"):
        assert "Beam decision timing unavailable:" in completed.stderr
        assert not receipt.exists()
    else:
        assert not completed.stderr
        timing = json.loads(receipt.read_text(encoding="utf-8"))
        assert timing["metrics"]["beam_worker_decision"]["count"] == 1
