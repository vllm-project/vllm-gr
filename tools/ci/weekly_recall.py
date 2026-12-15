# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run full-split OneRec Recall separately from the fixed-sample Ready gate."""

import argparse
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import regex as re

from benchmarks.baseline import read_json, write_json
from benchmarks.beam_search.measure_onerec_recall import batch_ranges, sha256_file
from tests.e2e.beam_recall_gate import _prepare_inputs, _run_logged
from tests.helpers.paths import REPO_ROOT

MODEL = "OpenOneRec/OneRec-1.7B"
REVISION = "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"
GROUPS = {"sid2pid": ("video", "ad", "label_cond", "interactive"), "sid2iid": ("product",)}
TEMPERATURES = (0.6, 1.0)


def splits(dataset):
    import pyarrow.parquet as pq

    from benchmarks.open_one_rec.open_one_rec_loader import TASK_REGISTRY

    result = {}
    for tasks in GROUPS.values():
        for task in tasks:
            split = TASK_REGISTRY[task].config.get("splits", ["test"])[0]
            path = dataset / task / f"{task}_{split}.parquet"
            result[task] = (pq.read_metadata(path).num_rows, sha256_file(path))
    return result


def valid_replays(graph, device, full_batches):
    # The collector snapshots before any B=2 or B=1 tail. Only B=4 calls count.
    if not isinstance(graph, dict):
        return False
    if device == "npu":
        workers = graph.get("decode_workers")
        captures = graph.get("captured_shapes")
        expected = 2 * full_batches
        return (
            graph.get("stats_api") == "ascend_v2"
            and isinstance(workers, list)
            and bool(workers)
            and isinstance(captures, list)
            and len(captures) == len(workers)
            and all([4, 128] in shapes for shapes in captures)
            and all(
                isinstance(worker, dict)
                and worker.get("full_dispatches") == worker.get("expected") == expected
                and type(worker.get("fallbacks")) is int
                and worker["fallbacks"] == 0
                for worker in workers
            )
        )
    captures = graph.get("captures")
    profiles = graph.get("effective_profiles")
    if not isinstance(captures, list) or not captures or not isinstance(profiles, list):
        return False
    expected = full_batches * len(captures)
    dispatches = graph.get("dispatches", {})
    return (
        graph.get("stats_api") == "native_v2"
        and len(profiles) == len(captures)
        and all(any(width == 4 for _, width in shapes) for shapes in captures)
        and isinstance(dispatches, dict)
        and graph.get("expected_b4_replays") == dispatches.get("replay:4") == expected
        and all(
            type(v) is int and v == 0 for k, v in dispatches.items() if k.startswith("fallback:4:")
        )
    )


def observation(path, task, source, temperature, device, commit):
    metrics = read_json(path)
    size, source_digest = source
    batches = Counter(str(end - start) for start, end in batch_ranges(size, 4))
    for key in ("prompt_workload_digest", "constraint_workload_digest"):
        digest = metrics.get(key)
        if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError(f"{task}: invalid input identity in {key}")
    accelerator = metrics["runtime_provenance"]["accelerator"]
    if (
        metrics["task"] != task
        or metrics["commit"] != commit
        or metrics["model_revision"] != REVISION
        or type(metrics["temperature"]) not in (float, int)
        or metrics["temperature"] != temperature
        or metrics["beam_width"] != 128
        or metrics["batch_size"] != 4
        or size < 4
        or type(metrics["total_samples"]) is not int
        or metrics["total_samples"] != size
        or metrics["source_sha256"] != source_digest
        or len(metrics["sample_ids"]) != size
        or any(
            type(item) is not int or item != index
            for index, item in enumerate(metrics["sample_ids"])
        )
        or metrics["batch_counts"] != dict(batches)
        or any(type(count) is not int for count in metrics["batch_counts"].values())
        or not valid_replays(metrics["graph_runtime"], device, batches["4"])
        or metrics["effective_max_num_batched_tokens"]
        != metrics["engine_config"]["max_num_batched_tokens"]
        or not isinstance(accelerator, str)
        or not accelerator.strip()
    ):
        raise ValueError(f"{task}: incomplete or mismatched full-split measurement")
    for key in ("recall@32", "pid_recall@32"):
        score = metrics[key]
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError(f"{task}: invalid {key}")
    return {
        "task": task,
        "accelerator": accelerator,
        "temperature": temperature,
        "samples": size,
        "source_sha256": source_digest,
        "recall@32": metrics["recall@32"],
        "pid_recall@32": metrics["pid_recall@32"],
        "prompt_workload_digest": metrics["prompt_workload_digest"],
        "constraint_workload_digest": metrics["constraint_workload_digest"],
        "engine_config": metrics["engine_config"],
        "graph_profile": metrics["graph_profile"],
        "runtime_provenance": metrics["runtime_provenance"],
    }


def measure(device, output, work, model, dataset, triples, sources, commit):
    env = {**os.environ, "VLLM_GR_TARGET_DEVICE": device, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    env.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    env.pop("V1_RECALL_DIAGNOSTICS", None)
    platform = []
    if device == "cuda":
        # Four prompts can occupy up to 4 * 8192 tokens on the full split.
        platform = [
            "--gpu-memory-utilization",
            "0.7",
            "--prefill-token-buckets",
            "12288",
            "16384",
            "22808",
            "32768",
        ]
    rows = []
    for temperature in TEMPERATURES:
        directory = output / f"temperature-{temperature}"
        directory.mkdir(parents=True)
        for group, tasks in GROUPS.items():
            # Omitting --num-prompts selects the complete ordered Parquet split.
            _run_logged(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.beam_search.measure_onerec_recall",
                    "--device",
                    device,
                    "--model",
                    str(model),
                    "--model-revision",
                    REVISION,
                    "--dataset-path",
                    str(dataset),
                    "--catalog-path",
                    str(triples[group]),
                    "--constraint-artifact",
                    str(work / f"{group}-{temperature}.safetensors"),
                    "--task-types",
                    *tasks,
                    "--batch-size",
                    "4",
                    "--n",
                    "128",
                    "--temperature",
                    str(temperature),
                    "--result-dir",
                    str(directory),
                    *platform,
                ],
                env,
                directory / f"{group}.log",
            )
            for task in tasks:
                (path,) = (directory / task).glob(f"*_bw128_bs4_{sources[task][0]}.json")
                row = observation(path, task, sources[task], temperature, device, commit)
                rows.append({**row, "metrics": str(path.relative_to(output))})

    if len({row["accelerator"] for row in rows}) != 1:
        raise ValueError("Device changed during the weekly run")
    for task in sources:
        first, *others = [row for row in rows if row["task"] == task]
        for key in (
            "prompt_workload_digest",
            "constraint_workload_digest",
            "engine_config",
            "graph_profile",
            "runtime_provenance",
        ):
            if any(first[key] != other[key] for other in others):
                raise ValueError(f"{task}: workload identity changed between temperatures in {key}")
    return rows


def report(output, rows, device, commit):
    write_json(
        output / "summary.json",
        {
            "commit": commit,
            "device": device,
            "model": MODEL,
            "model_revision": REVISION,
            "beam_width": 128,
            "batch_size": 4,
            "build_url": os.getenv("BUILDKITE_BUILD_URL"),
            "job_id": os.getenv("BUILDKITE_JOB_ID"),
            "measurements": rows,
        },
    )
    lines = [
        f"## Weekly OneRec Recall on {device} ({commit})",
        "",
        "Full splits, batch size 4 and beam width 128. No Ready thresholds applied.",
        "",
        "| Accelerator | Task | Temperature | Rows | SID Recall@32 | PID Recall@32 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['accelerator']} | {row['task']} | {row['temperature']} | "
            f"{row['samples']} | {row['recall@32']:.6%} | {row['pid_recall@32']:.6%} |"
        )
    text = "\n".join(lines) + "\n"
    (output / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "npu"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    if os.environ.get("BUILDKITE_COMMIT", commit) != commit:
        raise ValueError("Build commit differs from the checkout")
    from huggingface_hub import snapshot_download

    model = snapshot_download(repo_id=MODEL, revision=REVISION)
    with TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        dataset, triples = _prepare_inputs(work)
        rows = measure(args.device, output, work, model, dataset, triples, splits(dataset), commit)
        report(output, rows, args.device, commit)


if __name__ == "__main__":
    main()
