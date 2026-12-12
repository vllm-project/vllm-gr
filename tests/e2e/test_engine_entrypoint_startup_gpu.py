# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Exercise the process bootstrap and session transport through public entry points."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.helpers import entrypoint_drivers
from tests.helpers.entrypoint_drivers import (
    CUDA_ROWS,
    KV_CACHE_BYTES,
    PREFIX_CACHE_QUEUE_TOKENS,
    check_grpc,
    check_http,
)
from tests.helpers.processes import stop_process_group


@pytest.mark.slow
@pytest.mark.model_test
@pytest.mark.cuda_ready
@pytest.mark.timeout(420)
@pytest.mark.parametrize(
    ("entrypoint", "block_size"),
    [("offline", 16), ("offline", 64), ("http", 16), ("grpc", 64), ("grpc-prefill-budget", 64)],
)
def test_engine_entrypoint_startup(tmp_path: Path, entrypoint: str, block_size: int) -> None:
    import torch

    from examples.online_serving.grpc.prepare_model import prepare_model

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    prefill_budget_case = entrypoint == "grpc-prefill-budget"
    grpc_entrypoint = entrypoint == "grpc" or prefill_budget_case
    prefix_caching = entrypoint == "http" or prefill_budget_case
    if grpc_entrypoint:
        pytest.importorskip("smg_grpc_servicer", reason="install vllm-gr[grpc]")

    model, config = prepare_model(tmp_path)
    env = dict(
        os.environ,
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1",
    )
    env.pop("PYTHONPATH", None)
    env.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    address = f"127.0.0.1:{port}"
    if entrypoint == "offline":
        cmd = [
            sys.executable,
            "-I",
            str(entrypoint_drivers.__file__),
            str(model),
            str(config),
            "--block-size",
            str(block_size),
        ]
    else:
        cmd = [
            sys.executable,
            "-I",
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
            "--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching",
            "--max-model-len",
            "64",
            "--max-num-batched-tokens",
            "64" if prefix_caching else "128",
            "--max-num-seqs",
            "16",
            "--max-num-queued-reqs",
            str(len(CUDA_ROWS)),
            "--max-num-queued-tokens",
            str(PREFIX_CACHE_QUEUE_TOKENS if prefix_caching else sum(map(len, CUDA_ROWS))),
            "--kv-cache-memory-bytes",
            str(KV_CACHE_BYTES),
            "--block-size",
            str(block_size),
            "--enforce-eager",
        ]
        if grpc_entrypoint:
            cmd.append("--grpc")
        else:
            env["VLLM_SERVER_DEV_MODE"] = "1"
            env["VLLM_LOGGING_LEVEL"] = "INFO"

    log = tmp_path / "engine.log"
    with log.open("w") as stream:
        child = subprocess.Popen(
            cmd,
            cwd=tmp_path,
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
                check_http(address, model, CUDA_ROWS, log=log)
            else:
                check_grpc(
                    address,
                    CUDA_ROWS,
                    prefill_budget_case=prefill_budget_case,
                    check_queue_limit=True,
                )
        finally:
            stop_process_group(child)
