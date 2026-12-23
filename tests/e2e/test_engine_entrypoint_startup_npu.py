# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Exercise the process bootstrap and session transport through public entry points on Ascend.

Serve a tiny random Qwen3 with unconstrained Beam through the offline, HTTP
and gRPC entry points. The request checks are shared with the CUDA variant.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.helpers import entrypoint_drivers
from tests.helpers.entrypoint_drivers import NPU_ROWS, check_grpc, check_http
from tests.helpers.npu import require_npu
from tests.helpers.paths import REPO_ROOT
from tests.helpers.processes import stop_process_group

require_npu(allow_module_level=True)

pytestmark = pytest.mark.npu_test

_MEMORY_UTILIZATION = "VLLM_GR_TEST_GPU_MEMORY_UTILIZATION"


def _memory_utilization() -> float:
    """Reservation for the KV cache.

    The CUDA default is kept so the two variants request the same budget. A
    smaller value allows the tiny model to share an occupied device; the
    weights and activations need well under 1 GiB.
    """
    raw = os.environ.get(_MEMORY_UTILIZATION, "0.1")
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{_MEMORY_UTILIZATION} must be a floating-point value in (0, 1]") from exc
    if not 0 < value <= 1:
        raise ValueError(f"{_MEMORY_UTILIZATION} must be in (0, 1]")
    return value


@pytest.mark.l3
@pytest.mark.slow
@pytest.mark.model_test
@pytest.mark.timeout(420)
@pytest.mark.parametrize("entrypoint", ["offline", "http", "grpc"])
def test_engine_entrypoint_startup_npu(tmp_path: Path, entrypoint: str) -> None:
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from examples.online_serving.grpc.prepare_model import prepare_beam_inputs

    if entrypoint == "grpc":
        pytest.importorskip("smg_grpc_servicer", reason="install vllm-gr[grpc]")

    model, config = prepare_beam_inputs(tmp_path)
    torch.manual_seed(7)
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=128,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=128,
            max_position_embeddings=128,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval().save_pretrained(model)
    utilization = _memory_utilization()
    env = dict(
        os.environ,
        USE_TF="0",
        VLLM_PLUGINS="vllm_gr,vllm_gr_ascend",
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1",
        PYTHONPATH=os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]),
    )
    env.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    address = f"127.0.0.1:{port}"
    if entrypoint == "offline":
        cmd = [
            sys.executable,
            str(entrypoint_drivers.__file__),
            str(model),
            str(config),
            "--memory-utilization",
            str(utilization),
        ]
    else:
        cmd = [
            sys.executable,
            "-m",
            "vllm_gr.entrypoints.cli.main",
            "serve",
            str(model),
            "--gr",
            "--config",
            str(config),
            "--dtype",
            "float16",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--async-scheduling",
            "--no-enable-chunked-prefill",
            "--no-enable-prefix-caching",
            "--max-model-len",
            "64",
            "--max-num-batched-tokens",
            "128",
            "--max-num-seqs",
            "16",
            "--gpu-memory-utilization",
            str(utilization),
            "--enforce-eager",
        ]
        if entrypoint == "grpc":
            cmd.append("--grpc")

    log = tmp_path / "engine.log"
    with log.open("w") as stream:
        child = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            if entrypoint == "offline":
                assert child.wait(timeout=300) == 0, log.read_text()[-8000:]
                return
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                assert child.poll() is None, log.read_text()[-8000:]
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except OSError:
                    time.sleep(0.2)
            else:
                pytest.fail(f"Server startup timed out: {log.read_text()[-8000:]}")
            if entrypoint == "http":
                check_http(address, model, NPU_ROWS)
            else:
                check_grpc(address, NPU_ROWS)
        finally:
            stop_process_group(child)
