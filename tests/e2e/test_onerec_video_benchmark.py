# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run the OneRec Video-100 benchmark gate on CUDA, Ascend, or MLU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import warnings
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import Any, cast

import pytest

from tests.helpers.paths import REPO_ROOT
from tools.ci.read_benchmark_metrics import (
    ACCURACY_KEYS,
    read_accuracy,
    read_metrics,
    read_serving,
)
from tools.ci.resolve_benchmark_policy import load_policy, resolve_policy

pytestmark = [
    pytest.mark.l4,
    pytest.mark.model_test,
    pytest.mark.slow,
    pytest.mark.timeout(3000),
]

BEAM_WIDTH = 128
NUM_VIDEO_PROMPTS = 100
ENDPOINT = "/v1/completions"
BENCHMARK_MODULE = "benchmarks.open_one_rec"
DATASET_REPO = "OpenOneRec/OpenOneRec-RecIF"
BASELINE_PATH = REPO_ROOT / "tests/baseline/onerec_video_benchmark.json"
PERFORMANCE_GATES = {
    "offline elapsed_time": ("ELAPSED_TIME_OFFLINE_THRESHOLD", "OFFLINE_ELAPSED_FAILURE_MODE"),
    "online elapsed_time": ("ELAPSED_TIME_ONLINE_THRESHOLD", "ONLINE_ELAPSED_FAILURE_MODE"),
    "P99 TTFT": ("P99_TTFT_THRESHOLD", "P99_TTFT_FAILURE_MODE"),
    "P99 TPOT": ("P99_TPOT_THRESHOLD", "P99_TPOT_FAILURE_MODE"),
}
ACCURACY_THRESHOLDS = ("PASS_AT_1_THRESHOLD", "PASS_AT_32_THRESHOLD", "RECALL_AT_32_THRESHOLD")


def detect_accelerator() -> tuple[str, str]:
    import torch

    if torch.cuda.is_available():
        return "gpu", torch.cuda.get_device_name()
    try:
        import torch_npu
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch_npu.npu.is_available():
            return "npu", torch_npu.npu.get_device_name()
    raise pytest.fail.Exception(
        "OneRec Video-100 requires a visible CUDA or Ascend device for the upstream profile"
    )


def resolve_device_baseline(device: str, model: str) -> dict[str, str]:
    baseline = load_policy(BASELINE_PATH)
    boards = baseline["device_overrides"].get(device, {}).get("boards", {})
    names = {name.casefold(): name for name in boards}
    board = names.get(model.strip().casefold())
    if board is None:
        warnings.warn(
            f"No Video-100 baseline for {device} model {model!r}; "
            "using the default baseline thresholds.",
            stacklevel=2,
        )
        board = model.strip()
    return cast("dict[str, str]", resolve_policy(baseline, device, board))


def build_gr_overrides(model: Path, triples: Path, artifact: Path, backend: str) -> dict[str, Any]:
    from vllm_gr.constraints.artifact_builder import build_single_trie_artifact

    digest, tokenizer_digest = build_single_trie_artifact(model, triples, artifact)
    overrides: dict[str, Any] = {
        "beam_width": [BEAM_WIDTH] * 3,
        "beam_graph_enabled": backend == "cuda",
        "worker_decision": True,
        "constraint_table": {
            "backend": "platform" if backend == "mlu" else backend,
            "max_top_k": BEAM_WIDTH,
            "path": str(artifact.resolve()),
            "digests": {"artifact": digest, "tokenizer": tokenizer_digest},
        },
        "candidate_width": [BEAM_WIDTH] * 3,
    }
    if backend == "mlu":
        overrides.update(beam_batch_sizes=[1], prefill_graph_enabled=False, mlu_paged_decode=False)
    return overrides


def server_command(
    model: str, port: int, gr_overrides: dict[str, Any], *, mlu: bool = False
) -> list[str]:
    frontend_args = (
        [
            "--host",
            "127.0.0.1",
            "--dtype",
            "bfloat16",
            "--enforce-eager",
            "--disable-log-stats",
        ]
        if mlu
        else []
    )
    return [
        sys.executable,
        "-m",
        "vllm_gr.entrypoints.cli.main",
        "serve",
        "--gr",
        model,
        "--attention-config",
        '{"backend":"CUSTOM"}',
        "--gr-config",
        json.dumps(gr_overrides),
        "--async-scheduling",
        "--no-enable-chunked-prefill",
        "--port",
        str(port),
        "--seed",
        "123",
        *frontend_args,
        "--max-logprobs",
        str(BEAM_WIDTH) if mlu else "512",
        "--max-num-seqs" if mlu else "--max_num_seqs",
        str(BEAM_WIDTH) if mlu else "2048",
        "--max-num-batched-tokens" if mlu else "--max_num_batched_tokens",
        "8192" if mlu else "16384",
        "--scheduling-policy",
        "priority",
    ]


def wait_for_server(server: subprocess.Popen[bytes], port: int, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        assert server.poll() is None, f"OneRec server exited with code {server.returncode}"
        connection = HTTPConnection("127.0.0.1", port, timeout=min(2, remaining))
        try:
            connection.request("GET", "/v1/models")
            if connection.getresponse().status == 200:
                return
        except (OSError, HTTPException):
            pass
        finally:
            connection.close()
        time.sleep(min(2, max(0, deadline - time.monotonic())))
    pytest.fail(f"OneRec server did not become ready within {timeout}s")


def check_metric(
    label: str, value: float, threshold: float, mode: str, *, minimum: bool = False
) -> None:
    passed = value >= threshold if minimum else value <= threshold
    relation = ">=" if minimum else "<="
    message = f"{label}: {value} (required {relation} {threshold})"
    if passed:
        print(message)
    elif mode == "warning":
        warnings.warn(message, stacklevel=2)
    else:
        pytest.fail(message)


def check_accuracy(
    results: Path,
    phase: str,
    accuracy_gates: list[float],
    accuracy_mode: str,
    elapsed_gate: tuple[float, str] | None,
    *,
    expected_samples: int | None = None,
) -> None:
    files = list(results.glob("*.json"))
    assert len(files) == 1, f"Expected one accuracy result in {results}, found {files}"
    metrics = read_metrics(files[0])
    if expected_samples is not None:
        assert metrics.get("total_samples") == expected_samples, (
            f"Expected {expected_samples} evaluated {phase} samples, got {metrics.get('total_samples')}"
        )
    *accuracy, elapsed = read_accuracy(metrics)
    for key, value, threshold in zip(ACCURACY_KEYS[:3], accuracy, accuracy_gates, strict=True):
        check_metric(f"{phase} {key}", value, threshold, accuracy_mode, minimum=True)
    if elapsed_gate is None:
        print(f"{phase} elapsed_time: {elapsed}")
    else:
        check_metric(f"{phase} elapsed_time", elapsed, *elapsed_gate)


def run_module(module: str, *args: str, env: dict[str, str] | None = None) -> None:
    subprocess.run([sys.executable, "-m", module, *args], cwd=REPO_ROOT, check=True, env=env)


@pytest.mark.gpu_test
@pytest.mark.npu_test
def test_onerec_video_benchmark() -> None:
    run_video_benchmark(*detect_accelerator())


def mlu_video_dataset() -> Path:
    supplied = os.environ.get("VLLM_GR_BENCHMARK_DATASET")
    if supplied:
        dataset = Path(supplied).resolve()
    else:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            snapshot = snapshot_download(DATASET_REPO, repo_type="dataset", local_files_only=True)
        except LocalEntryNotFoundError:
            pytest.skip(
                "Set VLLM_GR_BENCHMARK_DATASET to the authorized OneRec benchmark_data directory"
            )
        dataset = Path(snapshot) / "benchmark_data"
    if not (dataset / "sid2pid.json").is_file() or not any(
        (dataset / name).is_file() for name in ("video/video_test.parquet", "video_test.parquet")
    ):
        message = f"{dataset} must contain sid2pid.json and the Video test parquet"
        if supplied:
            pytest.fail(message)
        pytest.skip(message)
    return dataset


@pytest.mark.mlu_test
def test_onerec_video_benchmark_mlu() -> None:
    pytest.importorskip("torch_mlu")
    import torch

    if not torch.mlu.is_available():
        pytest.skip("OneRec Video-100 requires a visible MLU device")
    run_video_benchmark("mlu", torch.mlu.get_device_name())


def run_video_benchmark(device: str, accelerator: str) -> None:
    model_path = os.environ.get("VLLM_GR_TEST_MODEL")
    model = "OpenOneRec/OneRec-1.7B"
    if model_path:
        local_model = Path(model_path).resolve()
        assert (local_model / "config.json").is_file(), f"Model config missing in {local_model}"
        model = str(local_model)

    mlu = device == "mlu"
    if mlu:
        dataset = mlu_video_dataset()
    else:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            DATASET_REPO, repo_type="dataset", allow_patterns="benchmark_data/*"
        )
        dataset = Path(snapshot) / "benchmark_data"
        assert dataset.is_dir(), (
            f"{DATASET_REPO} snapshot has no benchmark_data directory: {snapshot}"
        )
    backend = "cuda" if device == "gpu" else device
    if mlu:
        baseline = load_policy(BASELINE_PATH)
        accuracy = baseline["thresholds"]["accuracy"]
        accuracy_gates = [
            float(accuracy[key]) for key in ("pass_at_1_min", "pass_at_32_min", "recall_at_32_min")
        ]
        accuracy_mode = baseline["failure_modes"]["accuracy"]
        performance_gates = None
        baseline_board = "shared accuracy floors"
    else:
        policy = resolve_device_baseline(device, accelerator)
        accuracy_mode = policy["ACCURACY_FAILURE_MODE"]
        accuracy_gates = [float(policy[key]) for key in ACCURACY_THRESHOLDS]
        performance_gates = {
            label: (float(policy[threshold]), policy[mode])
            for label, (threshold, mode) in PERFORMANCE_GATES.items()
        }
        baseline_board = policy["BENCHMARK_BOARD_ID"]
    runtime_env = (
        dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1", VLLM_WORKER_MULTIPROC_METHOD="spawn")
        if mlu
        else None
    )
    expected_samples = NUM_VIDEO_PROMPTS if mlu else None

    config_dir = Path(
        os.environ.get("VLLM_GR_BENCHMARK_CONFIG_DIR") or REPO_ROOT / "generated_data/benchmark_v1"
    ).resolve()
    config_dir.mkdir(parents=True, exist_ok=True)
    results = Path(tempfile.mkdtemp(prefix="onerec-results.", dir=config_dir))

    catalog_path = os.environ.get("CATALOG_PATH")
    catalog = Path(catalog_path).resolve() if catalog_path else results / "video_catalog.json"
    if catalog_path:
        assert catalog.is_file(), f"CATALOG_PATH must point to a video catalog: {catalog}"
    else:
        run_module(
            f"{BENCHMARK_MODULE}.tools.create_task_catalog",
            "-t",
            "video",
            "-d",
            str(dataset),
            "-o",
            str(catalog),
        )

    triples_path = os.environ.get("TRIPLES_PATH")
    triples = (
        Path(triples_path).resolve()
        if triples_path
        else catalog.with_name("video_constraint_triples.json")
    )
    if not triples.is_file():
        from tools.constraints.build_constraint_triples import process_catalog

        # Keep newly generated implicit triples in the current run directory.
        if not triples_path:
            triples = results / triples.name
        process_catalog(
            str(catalog), str(triples), begin_token="<|sid_begin|>", end_token="<|sid_end|>"
        )

    print(
        f"Accelerator: {accelerator}, baseline: {baseline_board}, "
        f"model: {model}, dataset: {dataset}"
    )
    print(f"Catalog: {catalog}, graph enabled: {backend == 'cuda'}, metrics directory: {results}")
    overrides = build_gr_overrides(
        model=Path(model),
        triples=triples,
        artifact=results / "constraint_table.safetensors",
        backend=backend,
    )
    common = [
        "--model",
        model,
        "--dataset-path",
        str(dataset),
        "--dataset-name",
        "onerec",
        "--task-type",
        "video",
        "--use-beam-search",
        "--n",
        str(BEAM_WIDTH),
    ]
    accuracy_module = f"{BENCHMARK_MODULE}.one_rec_acc_test"
    offline = results / "offline"
    run_module(
        accuracy_module,
        *common,
        "--result-dir",
        str(offline),
        "--num-prompts",
        str(NUM_VIDEO_PROMPTS),
        "--batch-size",
        "1",
        "--gr",
        json.dumps(overrides),
        *(["--enforce-eager"] if mlu else []),
        env=runtime_env,
    )
    check_accuracy(
        offline,
        "offline",
        accuracy_gates,
        accuracy_mode,
        performance_gates["offline elapsed_time"] if performance_gates is not None else None,
        expected_samples=expected_samples,
    )

    port = int(os.environ.get("VLLM_GR_BENCHMARK_PORT") or "7000")
    timeout = int(os.environ.get("VLLM_GR_BENCHMARK_SERVE_TIMEOUT") or "600")
    online_args = [
        "--backend",
        "openai",
        "--endpoint",
        ENDPOINT,
        "--port",
        str(port),
        "--max-concurrency",
        "1",
    ]
    serving_module = f"{BENCHMARK_MODULE}.one_rec_main"
    with subprocess.Popen(
        server_command(model, port, overrides, mlu=mlu), cwd=REPO_ROOT, env=runtime_env
    ) as server:
        try:
            wait_for_server(server, port, timeout)
            if performance_gates is not None:
                run_module(
                    serving_module,
                    "bench",
                    "serve",
                    *common,
                    *online_args,
                    "--num-prompts",
                    "5",
                    "--request-rate",
                    "1",
                )
                run_module(
                    serving_module,
                    "bench",
                    "serve",
                    *common,
                    *online_args,
                    "--num-prompts",
                    "10",
                    "--request-rate",
                    "0.5",
                    "--save-result",
                    "--result-dir",
                    str(results),
                    "--result-filename",
                    "serving.json",
                )
                failed, ttft, tpot = read_serving(read_metrics(results / "serving.json"))
                assert failed == 0, f"OneRec serving benchmark had {failed} failed requests"
                check_metric("P99 TTFT", float(ttft), *performance_gates["P99 TTFT"])
                check_metric("P99 TPOT", float(tpot), *performance_gates["P99 TPOT"])

            online = results / "online"
            run_module(
                accuracy_module,
                *common,
                *online_args,
                "--num-prompts",
                str(NUM_VIDEO_PROMPTS),
                "--result-dir",
                str(online),
                env=runtime_env,
            )
            check_accuracy(
                online,
                "online",
                accuracy_gates,
                accuracy_mode,
                performance_gates["online elapsed_time"] if performance_gates is not None else None,
                expected_samples=expected_samples,
            )
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
