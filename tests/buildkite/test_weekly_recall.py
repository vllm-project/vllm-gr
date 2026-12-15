# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check the weekly matrix with local metrics and no accelerator."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmarks.baseline import read_json, write_json
from tests.helpers.paths import REPO_ROOT
from tools.ci import weekly_recall as weekly

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
SHA = "a" * 40


def metrics(task: str = "video", temperature: float = 0.6, device: str = "cuda") -> dict[str, Any]:
    return {
        "commit": SHA,
        "model_revision": weekly.REVISION,
        "task": task,
        "temperature": temperature,
        "batch_size": 4,
        "beam_width": 128,
        "source_sha256": "dataset",
        "total_samples": 1003,
        "sample_ids": list(range(1003)),
        "batch_counts": {"4": 250, "2": 1, "1": 1},
        "runtime_provenance": {"accelerator": "NVIDIA L4" if device == "cuda" else "Ascend"},
        "engine_config": {"max_num_batched_tokens": 8192},
        "effective_max_num_batched_tokens": 8192,
        "graph_profile": {"prefill_bucket_grid": "8192"}
        if device == "cuda"
        else {"backend": "ascend_v2"},
        "graph_runtime": {
            "stats_api": "native_v2",
            "captures": [[[8192, 4]]],
            "effective_profiles": [{"runner": "MockRunner", "buckets": [8192]}],
            "dispatches": {"replay:4": 250},
            "expected_b4_replays": 250,
        }
        if device == "cuda"
        else {
            "stats_api": "ascend_v2",
            "captured_shapes": [[[4, 128]]],
            "decode_workers": [{"full_dispatches": 500, "expected": 500, "fallbacks": 0}],
        },
        "recall@32": 0.03,
        "pid_recall@32": 0.02,
        "constraint_workload_digest": "sha256:" + "b" * 64,
        "prompt_workload_digest": "sha256:" + "c" * 64,
    }


@pytest.mark.parametrize("device", ["cuda", "npu"])  # type: ignore[misc]
@pytest.mark.parametrize(
    "drift",
    [None, "prompt_workload_digest", "graph_profile", "runtime_provenance", "engine_config"],
)  # type: ignore[misc]
def test_weekly_full_split_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str, drift: str | None
) -> None:
    calls = []

    def run(command: list[str], env: dict[str, str], log: Path) -> None:
        assert "--num-prompts" not in command and "--source-commit" not in command
        assert env["VLLM_GR_TARGET_DEVICE"] == device and "VLLM_USE_V2_MODEL_RUNNER" not in env
        assert ("--prefill-token-buckets" in command) == (device == "cuda")
        assert command[command.index("--device") + 1] == device
        assert command[command.index("--model-revision") + 1] == weekly.REVISION
        tasks = command[command.index("--task-types") + 1 : command.index("--batch-size")]
        temperature = float(command[command.index("--temperature") + 1])
        out = Path(command[command.index("--result-dir") + 1])
        assert log.parent == out
        calls.append((temperature, tasks))
        for task in tasks:
            data = metrics(task, temperature, device)
            if drift and temperature == 1.0 and task == "video":
                if drift == "prompt_workload_digest":
                    data[drift] = "sha256:" + "d" * 64
                else:
                    data[drift]["extra"] = "changed"
            write_json(out / task / f"model_{task}_bw128_bs4_1003.json", data)

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setattr(weekly, "_run_logged", run)
    names = {"video", "ad", "product", "label_cond", "interactive"}
    output = tmp_path / "report"

    def measure() -> Any:
        return weekly.measure(
            device,
            output,
            tmp_path,
            "model",
            tmp_path,
            {group: tmp_path / group for group in ("sid2pid", "sid2iid")},
            {task: (1003, "dataset") for task in names},
            SHA,
        )

    if drift:
        with pytest.raises(ValueError, match="identity"):
            measure()
        return
    rows = measure()
    assert len(calls) == 4
    assert len(rows) == 10 and {(row["task"], row["temperature"]) for row in rows} == {
        (name, t) for name in names for t in (0.6, 1.0)
    }
    weekly.report(output, rows, device, SHA)
    summary = read_json(output / "summary.json")
    assert summary["measurements"] == rows and summary["device"] == device
    assert "3.000000% | 2.000000%" in (output / "summary.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(  # type: ignore[misc]
    "key,value",
    [
        ("sample_ids", list(range(1000))),
        ("total_samples", 1000),
        ("batch_counts", {"4": 250}),
        ("source_sha256", "other"),
        ("commit", "other"),
        ("temperature", 1.0),
        ("beam_width", 64),
        ("graph_runtime", {"stats_api": "legacy_v1"}),
        ("recall@32", True),
        ("pid_recall@32", 1.1),
        ("model_revision", "other"),
        ("task", "ad"),
    ],
    ids=[
        "ids",
        "size",
        "tail",
        "source",
        "commit",
        "temperature",
        "width",
        "graph",
        "bool",
        "range",
        "model",
        "task",
    ],
)
def test_weekly_rejects_incomplete_evidence(tmp_path: Path, key: str, value: object) -> None:
    path = tmp_path / "metrics.json"
    write_json(path, {**metrics(), key: value})
    with pytest.raises(ValueError, match="video"):
        weekly.observation(path, "video", (1003, "dataset"), 0.6, "cuda", SHA)


def test_weekly_upload_is_explicit_and_separate_from_ready() -> None:
    root = REPO_ROOT / ".buildkite"
    steps = yaml.safe_load((root / "ci-steps.yml").read_text())["steps"]
    (upload,) = [s for s in steps if s.get("key") == "upload-weekly-recall"]
    assert 'build.env("WEEKLY_RECALL") == "1"' in upload["if"]
    assert (
        'build.branch == "main"' in upload["if"] and "build.pull_request.id == null" in upload["if"]
    )
    assert upload["command"].endswith("--upload .buildkite/weekly-recall.yml")
    jobs = yaml.safe_load((root / "weekly-recall.yml").read_text())["steps"]
    assert len(jobs) == 2
    for job, device, preset in zip(jobs, ("cuda", "npu"), ("l4_1", "a2b3_npu_1"), strict=True):
        assert job["mirror_hardwares"] == preset
        assert job["depends_on"] == [upload["key"], f"{device}-image-build"]
        assert f"--device {device}" in job["command"]
        assert f"weekly-recall/{device}/summary.*" in job["artifact_paths"]


@pytest.mark.parametrize(  # type: ignore[misc]
    "key,value",
    [
        ("prompt_workload_digest", None),
        ("constraint_workload_digest", ""),
        ("sample_ids", [False, True, *range(2, 1003)]),
        ("batch_counts", {"4": 250, "2": True, "1": True}),
        ("temperature", True),
        ("effective_max_num_batched_tokens", 4096),
    ],
    ids=["no-prompt", "no-constraint", "bool-ids", "bool-tail", "bool-temperature", "token-budget"],
)
def test_reject_invalid_full_split_metadata(tmp_path: Path, key: str, value: object) -> None:
    path = tmp_path / "measurement.json"
    write_json(path, {**metrics(temperature=1.0), key: value})
    with pytest.raises(ValueError, match="video"):
        weekly.observation(path, "video", (1003, "dataset"), 1.0, "cuda", SHA)


@pytest.mark.parametrize("device", ["cuda", "npu"])  # type: ignore[misc]
@pytest.mark.parametrize("error", ["absent", "too-few", "fallback", "uncaptured"])  # type: ignore[misc]
def test_full_batches_require_replays(tmp_path: Path, device: str, error: str) -> None:
    data = metrics(device=device)
    graph = data["graph_runtime"]
    if error == "absent":
        data["graph_runtime"] = {"stats_api": graph["stats_api"]}
    elif error == "uncaptured":
        graph["captures" if device == "cuda" else "captured_shapes"] = [[]]
    elif device == "cuda":
        if error == "too-few":
            graph["dispatches"]["replay:4"] = graph["expected_b4_replays"] = 249
        else:
            graph["dispatches"]["fallback:4:none"] = 1
    else:
        worker = graph["decode_workers"][0]
        if error == "too-few":
            worker["full_dispatches"] = worker["expected"] = 498
        else:
            worker["fallbacks"] = 1
    path = tmp_path / "measurement.json"
    write_json(path, data)
    with pytest.raises(ValueError, match="video"):
        weekly.observation(path, "video", (1003, "dataset"), 0.6, device, SHA)
