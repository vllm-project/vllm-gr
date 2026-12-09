# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Isolate the effect of the CUDA prefill reduction block on Video-100."""

import functools
import hashlib
import importlib.metadata
import itertools
import json
import os
import runpy
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

MERGE = "25c099b02081ac226ca76090bb06f1a504de815e"
MODEL_REV = "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"
DATA_REV = "8f7cf2ee0b949e955a87a708d02024687be232c8"
DATA_HASH = "66079915e3c3daab7df3487f9babb658df99ec1672c3ef42d7893d87cef2e6d8"
IMAGES = {
    "218": "4eab7b95fbeb101b1b01bdbdba7faec3bf6f4a93820103673a321050750c9edb",
}
UPSTREAM = "https://github.com/vllm-project/vllm-gr.git"
OUTPUT = Path("results/issue-1072")
FLOOR = 0.04415079365079366
TARGET = "triton_red_fused_3"


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def pipeline(upload: bool) -> None:
    import yaml

    helper = runpy.run_path(".buildkite/common/scripts/upload_pipeline.py")
    path = helper["HARDWARE_PATH"]
    hardware = yaml.safe_load(path.read_text(encoding="utf-8"))["mirror_hardwares"]
    steps = []
    for build, image in IMAGES.items():
        name = f"l4-video100-{build}"
        # Reload so both steps have their own pod and container configuration.
        hardware[name] = yaml.safe_load(path.read_text(encoding="utf-8"))["mirror_hardwares"]["l4_1"]
        plugin = hardware[name]["plugins"][0]["kubernetes"]
        container = plugin["podSpec"]["containers"][0]
        container["image"] = f"public.ecr.aws/q9t5s3a7/vllm-ci-test-repo@sha256:{image}"
        steps.append({
            "label": f"#1072 Video-100 L4 / forced R0_BLOCK / image #{build}",
            "key": name,
            "depends_on": "upload-issue-1072-l4",
            "timeout_in_minutes": 50,
            "mirror_hardwares": name,
            "command": f"python3 tools/ci/diagnose_video100_l4.py run {build}",
            "artifact_paths": [f"{OUTPUT}/{build}/**/*.json"],
        })
    helper["expand_steps"](steps, hardware)
    payload = yaml.safe_dump({"steps": steps}, sort_keys=False)
    if upload:
        subprocess.run(["buildkite-agent", "pipeline", "upload"], input=payload, text=True, check=True)
    else:
        print(payload)


def trace_reductions(path: Path) -> None:
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    original = CachingAutotuner._pre_launch
    run_kernel = CachingAutotuner.run
    block = int(os.environ.get("VLLM_GR_1072_R0_BLOCK", "0"))
    seen = set()
    pinned = {}

    def target(tuner):
        return TARGET in (tuner.inductor_meta.get("kernel_name"), getattr(tuner.fn, "__name__", None))

    @functools.wraps(original)
    def record(tuner, launcher, *args, **kwargs):
        config = launcher.config
        if any(key.startswith("R") and key.endswith("_BLOCK") for key in config.kwargs):
            meta = tuner.inductor_meta
            name = meta.get("kernel_name") or getattr(tuner.fn, "__name__", "")
            entry = {
                "kernel": name,
                "kwargs": dict(config.kwargs),
                "warps": config.num_warps,
                "stages": config.num_stages,
                "cache_hash": str(getattr(launcher, "cache_hash", "")),
                "dynamic_scale_rblock": meta.get("dynamic_scale_rblock"),
            }
            record_key = digest(entry)
            if record_key not in seen:
                seen.add(record_key)
                source = getattr(tuner.fn, "src", "") or ""
                entry["source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
                entry["pinned_target"] = id(tuner) in pinned and launcher is pinned[id(tuner)]
                with (path / f"reductions-{os.getpid()}.jsonl").open("a", encoding="utf-8") as out:
                    out.write(json.dumps(entry) + "\n")
        return original(tuner, launcher, *args, **kwargs)

    @functools.wraps(run_kernel)
    def run_with_fixed_block(tuner, *args, **kwargs):
        if not target(tuner):
            return run_kernel(tuner, *args, **kwargs)
        tuner_id = id(tuner)
        if tuner_id not in pinned:
            if not tuner.launchers:
                tuner.precompile()
            assert tuner.launchers, "No launchers after normal Inductor precompile"
            config = deepcopy(tuner.launchers[0].config)
            assert config.kwargs["R0_BLOCK"] in (64, 128)
            config.kwargs.update(R0_BLOCK=block, XBLOCK=4)
            config.num_warps = 4
            config.num_stages = 1
            config.found_by_combo_autotune = True
            config.found_by_coordesc = True
            tuner._ensure_kernel_loaded()
            pinned[tuner_id] = tuner._precompile_config(config).make_launcher()
        launchers, fast_launcher = tuner.launchers, tuner._cached_launcher
        try:
            tuner.launchers = [pinned[tuner_id]]
            tuner._cached_launcher = None
            return run_kernel(tuner, *args, **kwargs)
        finally:
            tuner.launchers = launchers
            tuner._cached_launcher = fast_launcher

    CachingAutotuner._pre_launch = record
    if block:
        CachingAutotuner.run = run_with_fixed_block


def benchmark(model: Path, dataset: Path, shared: Path, work: Path, output: Path) -> int:
    import vllm_gr
    from tests.e2e import test_onerec_video_benchmark as gate
    from tools.constraints.build_constraint_triples import process_catalog

    assert Path(vllm_gr.__file__).resolve().is_relative_to(Path.cwd())
    trace_reductions(output)
    from benchmarks.open_one_rec import one_rec_acc_test as accuracy

    overrides = shared / "overrides.json"
    if overrides.is_file():
        config = json.loads(overrides.read_text(encoding="utf-8"))
    else:
        catalog = shared / "catalog.json"
        triples = shared / "triples.json"
        gate.run_module(f"{gate.BENCHMARK_MODULE}.tools.create_task_catalog", "-t", "video",
                        "-d", str(dataset), "-o", str(catalog))
        process_catalog(str(catalog), str(triples), begin_token="<|sid_begin|>", end_token="<|sid_end|>")
        config = gate.build_gr_overrides(model, triples, shared / "constraint.safetensors", "cuda")
        write_json(overrides, config)
    evaluator = accuracy.TASK_REGISTRY["video"].evaluator_class
    evaluate = evaluator.evaluate

    def observe(self):
        metrics, rows = evaluate(self)
        assert len(self.samples) == len(rows) == 100
        public_rows = []
        for sample_id, sample in self.samples.items():
            # Publish fingerprints and the derived metrics only. The data is gated.
            public_rows.append({
                "prompt": digest(sample["prompt"]),
                "ground_truth": digest(sample["ground_truth"]),
                "top32": digest(sample["generations"][:32]),
                "recall@32": rows[sample_id]["recall@32"],
                "pass@1": rows[sample_id]["pass@1"],
            })
        write_json(output / "samples.json", public_rows)
        write_json(output / "metrics.json", {
            "sid_recall32": metrics["recall@32"],
            "pass_at_1": metrics["pass@1"],
            "pass_at_32": metrics["pass@32"],
            "old_l4_floor": FLOOR,
            "old_l4_pass": metrics["recall@32"] >= FLOOR,
            "constraint": config["constraint_table"]["digests"],
        })
        return metrics, rows

    evaluator.evaluate = observe
    sys.argv = ["one_rec_acc_test", "--model", str(model), "--dataset-path", str(dataset),
                "--dataset-name", "onerec", "--task-type", "video", "--use-beam-search",
                "--n", "128", "--num-prompts", "100", "--batch-size", "1",
                "--result-dir", str(work / "offline"), "--gr", json.dumps(config)]
    return accuracy.main()


def source_checkout(sha: str, folder: Path) -> None:
    present = subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True)
    if present.returncode:
        subprocess.run(["git", "fetch", "--depth=1", "--no-tags", UPSTREAM, sha], check=True)
    folder.mkdir()
    archive = folder.with_suffix(".tar")
    subprocess.run(["git", "archive", "-o", str(archive), sha], check=True)
    subprocess.run(["tar", "-xf", str(archive), "-C", str(folder)], check=True)
    archive.unlink()


def runtime_versions() -> dict:
    import torch
    import vllm

    assert vllm.__version__ == "0.30.0", vllm.__version__
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L4"
    packages = ("torch", "triton", "nvidia-nccl-cu13", "flashinfer-python", "transformers", "pyarrow", "pandas")
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"packages": versions, "vllm": vllm.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability()}


def run(build: str) -> int:
    from huggingface_hub import snapshot_download

    report_dir = (OUTPUT / build).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    runtime = runtime_versions()
    write_json(report_dir / "environment.json", {"runtime": runtime, "image": IMAGES[build],
               "model_revision": MODEL_REV, "dataset_revision": DATA_REV})
    model = Path(snapshot_download("OpenOneRec/OneRec-1.7B", revision=MODEL_REV))
    data = Path(snapshot_download("OpenOneRec/OpenOneRec-RecIF", repo_type="dataset", revision=DATA_REV,
                                 allow_patterns=["benchmark_data/video/*", "benchmark_data/sid2pid.json"]))
    data /= "benchmark_data"
    with (data / "video/video_test.parquet").open("rb") as video:
        assert hashlib.file_digest(video, "sha256").hexdigest() == DATA_HASH

    outcomes = {}
    seed_aot = {}
    with tempfile.TemporaryDirectory(prefix="video100-l4-") as tmp:
        root = Path(tmp)
        source = root / "source"
        source_checkout(MERGE, source)
        for label, block in (("seed", 0), ("rblock-128", 128), ("rblock-64", 64)):
            print(f"--- {label} {MERGE} R0_BLOCK={block or 'auto'}", flush=True)
            scratch = root / label
            scratch.mkdir()
            evidence = report_dir / label
            evidence.mkdir()
            env = dict(os.environ, PYTHONPATH=str(source), PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1",
                       VLLM_USE_V2_MODEL_RUNNER="1", VLLM_ENABLE_V1_MULTIPROCESSING="1",
                       VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_GR_1072_TRACE=str(evidence),
                       VLLM_GR_1072_R0_BLOCK=str(block), VLLM_CACHE_ROOT=str(root / "vllm"),
                       FLASHINFER_WORKSPACE_BASE=str(root / "flashinfer"),
                       TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"), TRITON_CACHE_DIR=str(root / "triton"))
            command = [sys.executable, str(Path(__file__).resolve()), "benchmark",
                       str(model), str(data), str(root), str(scratch), str(evidence)]
            saved, loaded = set(), set()
            with subprocess.Popen(command, cwd=source, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as child:
                assert child.stdout is not None
                for line in child.stdout:
                    print(line, end="", flush=True)
                    for marker, paths in (("saved AOT compiled function to ", saved),
                                          ("Directly load AOT compilation from path ", loaded)):
                        if marker in line:
                            paths.add(line.split(marker, 1)[1].split()[0])
                status = child.wait()
            outcomes[label] = {"sha": MERGE, "R0_BLOCK": block, "exit_code": status}
            summary = evidence / "metrics.json"
            if summary.is_file():
                outcomes[label].update(json.loads(summary.read_text(encoding="utf-8")))
            reductions = [json.loads(row) for path in evidence.glob("reductions-*.jsonl")
                          for row in path.read_text(encoding="utf-8").splitlines()]
            write_json(evidence / "reduction-configs.json", reductions)
            selected = [row for row in reductions if row["pinned_target"]]
            if status == 0:
                if not block:
                    assert saved and not loaded, "Seed must compile a fresh AOT artifact"
                    seed_aot = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in saved}
                else:
                    assert not saved and loaded == seed_aot.keys(), "Run did not reuse the seed AOT"
                    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in seed_aot.items())
                    assert selected and all(row["kwargs"]["R0_BLOCK"] == block for row in selected), selected
            outcomes[label]["verified_pins"] = selected
            outcomes[label]["aot_sha256"] = list(seed_aot.values())
            write_json(report_dir / "outcomes.json", outcomes)

    pairs = []
    successful = [label for label, record in outcomes.items() if record["exit_code"] == 0]
    for a, b in itertools.combinations(successful, 2):
        left, right = [json.loads((report_dir / label / "samples.json").read_text(encoding="utf-8"))
                       for label in (a, b)]
        aligned = all((l["prompt"], l["ground_truth"]) == (r["prompt"], r["ground_truth"])
                      for l, r in zip(left, right, strict=True))
        assert aligned, (a, b)
        pairs.append({"left": a, "right": b,
                      "changed_top32": sum(l["top32"] != r["top32"] for l, r in zip(left, right, strict=True)),
                      "changed_recall": [i for i, (l, r) in enumerate(zip(left, right, strict=True))
                                         if l["recall@32"] != r["recall@32"]]})
    write_json(report_dir / "comparisons.json", pairs)
    print(json.dumps({"outcomes": outcomes, "pairs": pairs}, indent=2), flush=True)
    return int(len(successful) != len(outcomes))


if __name__ == "__mp_main__" and os.environ.get("VLLM_GR_1072_TRACE"):
    trace_reductions(Path(os.environ["VLLM_GR_1072_TRACE"]))

if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "upload":
        pipeline(upload=True)
    elif mode == "render":
        pipeline(upload=False)
    elif mode == "run":
        raise SystemExit(run(*args))
    elif mode == "benchmark":
        raise SystemExit(benchmark(*map(Path, args)))
    else:
        raise ValueError(f"unknown mode {mode!r}")
