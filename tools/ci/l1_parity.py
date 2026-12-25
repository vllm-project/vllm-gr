# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare the unchanged Ready and Merge L1 selection on two workers."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path("l1-parity")


def selection():
    commands = []
    for tier, key in (("ready", "unit-tests"), ("merge", "merge-unit-tests")):
        pipeline = ROOT / ".buildkite" / f"test-cuda-{tier}.yml"
        steps = yaml.safe_load(pipeline.read_text(encoding="utf-8"))["steps"]
        (job,) = [s for s in steps if s.get("key") == key]
        commands.append(shlex.split(job["command"]))
    ready, merge = commands
    if ready != merge or ready[0] != "pytest" or "-n" not in ready:
        raise ValueError("Ready and Merge must share one pytest-xdist invocation")
    return ready[1:]


class Recorder:
    """Collect full node IDs on the xdist controller, including setup skips."""

    def __init__(self):
        self.ids = None
        self.outcomes = {}

    def pytest_xdist_node_collection_finished(self, node, ids):
        if self.ids is None:
            self.ids = list(ids)
        elif self.ids != list(ids):
            raise ValueError("Worker collections differ")

    def pytest_runtest_logreport(self, report):
        outcome = report.outcome
        if not report.failed and hasattr(report, "wasxfail"):
            outcome = "xfailed" if report.skipped else "xpassed"
        # A skipped teardown can follow a successful call. Keep both reports.
        self.outcomes.setdefault(report.nodeid, {})[report.when] = outcome


def write(name, value):
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / f"{name}.json").write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def record(lane):
    if os.environ.get("PYTEST_ADDOPTS", "").strip():
        raise ValueError("Unset PYTEST_ADDOPTS before collecting parity evidence")

    import pytest
    import torch

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if (lane == "cpu" and device is not None) or (lane == "l4" and device != "NVIDIA L4"):
        raise RuntimeError(f"Unexpected CUDA device for {lane}: {device}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if commit != os.environ["BUILDKITE_COMMIT"]:
        raise ValueError("Checkout differs from the requested build")
    args = selection()
    # Collection can fail on imports before the CPU marker filter runs.
    collect = list(args)
    index = collect.index("-n")
    del collect[index : index + 2]
    start = time.monotonic()
    subprocess.run([sys.executable, "-m", "pytest", "--collect-only", *collect], check=True)
    collected = time.monotonic()
    recorder = Recorder()
    # pytest can prepend ini addopts in place. Save the original pipeline selection.
    status = pytest.main(args.copy(), plugins=[recorder])
    write(
        lane,
        {
            "lane": lane,
            "device": device,
            "commit": commit,
            "args": args,
            "job": os.environ["BUILDKITE_JOB_ID"],
            "build": os.environ["BUILDKITE_BUILD_ID"],
            "collect_seconds": collected - start,
            "pytest_seconds": time.monotonic() - collected,
            "ids": recorder.ids,
            "outcomes": recorder.outcomes,
            "status": int(status),
        },
    )
    return int(status)


def queue_seconds(build, run):
    if build is None:
        return None
    if build["id"] != run["build"]:
        raise ValueError("Wrong Buildkite build")
    (job,) = [job for job in build["jobs"] if job["id"] == run["job"]]

    if job.get("step_key") != f"l1-parity-{run['lane']}":
        raise ValueError("Buildkite job belongs to another step")

    def timestamp(key):
        return datetime.fromisoformat(job[key].replace("Z", "+00:00"))

    wait = (timestamp("started_at") - timestamp("runnable_at")).total_seconds()
    if wait < 0:
        raise ValueError("Buildkite job started before it was runnable")
    return wait


def phase_counts(outcomes):
    counts = {phase: Counter() for phase in ("setup", "call", "teardown")}
    for nodeid, phases in outcomes.items():
        if not isinstance(phases, dict):
            raise ValueError(f"Missing phase results for {nodeid}")
        expected = {"setup", "teardown"}
        if phases.get("setup") == "passed":
            expected.add("call")
        if phases.keys() != expected:
            raise ValueError(f"Incomplete or inconsistent phase results for {nodeid}")
        for phase, outcome in phases.items():
            counts[phase][outcome] += 1
    return counts


def compare(cpu, l4, build=None):
    if any(not cpu[key] or cpu[key] != l4[key] for key in ("commit", "build", "args")):
        raise ValueError("Build, revision or pytest arguments differ")
    if cpu["args"] != selection():
        raise ValueError("Recorded arguments do not match the Ready and Merge selection")
    if cpu["job"] == l4["job"] or cpu["device"] is not None or l4["device"] != "NVIDIA L4":
        raise ValueError("Expected separate CPU and L4 workers")
    summary = {"commit": cpu["commit"], "build": cpu["build"]}
    for lane, run in (("cpu", cpu), ("l4", l4)):
        ids = run["ids"]
        outcomes = run["outcomes"]
        if (
            run["lane"] != lane
            or not run["job"]
            or not isinstance(ids, list)
            or not ids
            or not all(isinstance(name, str) and name for name in ids)
            or len(set(ids)) != len(ids)
            or not isinstance(outcomes, dict)
            or set(ids) != set(outcomes)
        ):
            raise ValueError(f"Incomplete or duplicate {lane} node IDs")
        summary[lane] = {
            "job": run["job"],
            "counts": phase_counts(outcomes),
            "collect_seconds": run["collect_seconds"],
            "pytest_seconds": run["pytest_seconds"],
            "queue_seconds": queue_seconds(build, run),
        }
    left, right = cpu["outcomes"], l4["outcomes"]
    summary["differences"] = {
        key: {"cpu": left.get(key), "l4": right.get(key)}
        for key in sorted(left.keys() | right.keys())
        if left.get(key) != right.get(key)
    }
    summary["coverage_matches"] = (
        not summary["differences"]
        and cpu["status"] == l4["status"] == 0
        and "passed" in summary["cpu"]["counts"]["call"]
        and all(
            set(counts) <= {"passed", "skipped", "xfailed"}
            for counts in summary["cpu"]["counts"].values()
        )
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cpu", "l4", "compare"))
    parser.add_argument("--build-json", type=Path, help="Buildkite Get a build response")
    args = parser.parse_args()
    if args.action != "compare":
        return record(args.action)
    cpu, l4 = [
        json.loads((OUTPUT / f"{lane}.json").read_text(encoding="utf-8")) for lane in ("cpu", "l4")
    ]
    build = json.loads(args.build_json.read_text(encoding="utf-8")) if args.build_json else None
    if os.getenv("BUILDKITE_BUILD_ID") and (
        cpu["build"] != os.environ["BUILDKITE_BUILD_ID"]
        or cpu["commit"] != os.environ.get("BUILDKITE_COMMIT")
    ):
        raise ValueError("Artifacts do not belong to this build and commit")
    result = compare(cpu, l4, build)
    write("comparison", result)
    print(json.dumps(result, indent=2))
    return int(not result["coverage_matches"])


if __name__ == "__main__":
    sys.exit(main())
