# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise the public OneRec MXFP example on an Ascend 950."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.paths import REPO_ROOT
from tests.helpers.processes import stop_process_group

pytestmark = [pytest.mark.npu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]


@pytest.mark.timeout(660)  # type: ignore[misc]
@pytest.mark.parametrize("fmt", ["MXFP4", "MXFP8"])  # type: ignore[misc]
def test_mxfp_beam_graph(fmt: str) -> None:
    variable = f"VLLM_GR_TEST_{fmt}_MODEL"
    model = os.environ.get(variable, "")
    if not model:
        pytest.skip(f"Set {variable} to a local OneRec ModelSlim checkpoint")
    descriptor = json.loads((Path(model) / "quant_model_description.json").read_text())
    expected = "W4A4_MXFP4" if fmt == "MXFP4" else "W8A8_MXFP8"
    assert descriptor["model.layers.0.self_attn.q_proj.weight"] == expected
    pytest.importorskip("torch_npu")
    from vllm_ascend.device.device_config import is_950

    if not is_950():
        pytest.skip("MXFP Beam requires Ascend 950")

    command = [
        sys.executable,
        "examples/offline_inference/beam_search/quickstart.py",
        "--model",
        model,
        "--quantization",
        fmt.lower(),
        "--constraint-backend",
        "npu",
        "--execution",
        "graph",
        "--beam-width",
        "128",
        "--print-beams",
        "128",
    ]
    with subprocess.Popen(
        command, cwd=REPO_ROOT, stdout=subprocess.PIPE, start_new_session=True
    ) as process:
        try:
            output, _ = process.communicate(timeout=600)
            stdout = output.decode()
            assert process.returncode == 0, stdout[-4000:]
        finally:
            stop_process_group(process)

    rows = [json.loads(line) for line in stdout.splitlines() if line.startswith('{"request":')]
    assert len(rows) == 128
    assert len({tuple(row["beam_token_ids"]) for row in rows}) == 128
    assert all(math.isfinite(row["cumulative_logprob"]) for row in rows)
    graphs = [
        json.loads(line)["npu_beam_graph"]
        for line in stdout.splitlines()
        if line.startswith('{"npu_beam_graph":')
    ]
    assert len(graphs) == 1
    assert graphs[0]["full_dispatches"] == 2
    assert graphs[0]["fallbacks"] == 0
