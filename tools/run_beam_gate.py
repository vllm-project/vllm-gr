# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run the official CUDA gate in an isolated checkout with a chosen GR configuration."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", choices=("recall", "performance"))
    parser.add_argument("--impl", choices=("native", "fused"), required=True)
    parser.add_argument("--fa-version", type=int, choices=(2, 3), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (
        args.output_dir or Path(f"{args.gate}_{args.impl}_fa{args.fa_version}_{stamp}")
    ).resolve()
    output.mkdir(parents=True, exist_ok=False)
    git = ["git", "-C", str(root)]
    with tempfile.TemporaryDirectory(suffix=f"_beam_gate_{stamp}") as tmp:
        tree = Path(tmp) / "src"
        subprocess.run(
            ["git", "clone", "--quiet", "--shared", "--no-checkout", str(root), str(tree)],
            check=True,
        )
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        subprocess.run(["git", "-C", str(tree), "checkout", "-q", "--detach", revision], check=True)
        patch = subprocess.check_output([*git, "diff", "--binary", "HEAD"])
        if patch:
            subprocess.run(
                ["git", "-C", str(tree), "apply", "--binary", "-"], input=patch, check=True
            )
        # Include uncommitted new source files when validating a local candidate.
        for name in subprocess.check_output(
            [
                *git,
                "ls-files",
                "--others",
                "--exclude-standard",
                "-z",
                "--",
                "vllm_gr",
                "tests",
                "benchmarks",
                "tools",
            ]
        ).split(b"\0"):
            if name:
                relative = Path(os.fsdecode(name))
                (tree / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / relative, tree / relative, follow_symlinks=False)

        config = tree / "vllm_gr/config/default_config.yaml"
        document = yaml.safe_load(config.read_text())
        gr = document["gr"]
        gr["enable_fused_beam_decode"] = args.impl == "fused"
        gr["prefill_flash_attn_version"] = args.fa_version
        document.setdefault("attention-config", {})["flash_attn_version"] = args.fa_version
        config.write_text(yaml.safe_dump(document, sort_keys=False))
        shutil.copyfile(config, output / "gr-defaults.yaml")
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(filter(None, (str(tree), os.getenv("PYTHONPATH")))),
        }
        if args.gate == "recall":
            env.update(V1_RECALL_OUTPUT_DIR=str(output), V1_RECALL_GPU_MEMORY_UTILIZATION="0.6")
        else:
            env["V1_PERF_OUTPUT_DIR"] = str(output)
        print(
            f"{args.gate} / {args.impl} / FA{args.fa_version} at {revision}: {output}", flush=True
        )
        command = [
            sys.executable,
            "-m",
            "pytest",
            "--run-slow",
            "--strict-test-levels",
            "-sv",
            f"tests/e2e/test_beam_v1_{args.gate}.py",
        ]
        # Preserve the official runner's output and status; validate observed
        # FA versions outside the benchmark's timed request.
        versions = set()
        fused_launch_versions = set()
        fallback = False
        with (
            (output / "gate.log").open("w") as log,
            subprocess.Popen(
                command,
                cwd=tree,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ) as process,
        ):
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                log.write(line)
                match = re.search(r"effective prefill FA(\d+), decode FA(\d+)", line)
                if match:
                    versions.add(tuple(map(int, match.groups())))
                match = re.search(r"Launched fused Beam decode with FA(\d+) configuration", line)
                if match:
                    fused_launch_versions.add(int(match.group(1)))
                if "Fused Beam decode fell back to native" in line:
                    fallback = True
            code = process.wait()
        expected_launches = {args.fa_version} if args.impl == "fused" else set()
        errors = []
        if versions != {(args.fa_version, args.fa_version)}:
            errors.append(f"Expected prefill and decode FA{args.fa_version}; observed {versions}")
        if fused_launch_versions != expected_launches:
            errors.append(
                f"Unexpected fused dispatch evidence for {args.impl}: {fused_launch_versions}"
            )
        if args.impl == "fused" and fallback:
            errors.append("The fused gate observed a native Beam decode fallback")
        observation = {
            "revision": revision,
            "impl": args.impl,
            "fa_version": args.fa_version,
            "observed_prefill_decode_versions": sorted(versions),
            "observed_fused_launch_versions": sorted(fused_launch_versions),
            "observed_pure_decode_fallback": fallback,
            "pytest_exit_code": code,
            "dispatch_errors": errors,
        }
        (output / "dispatch.json").write_text(json.dumps(observation, indent=2) + "\n")
        for error in errors:
            print(error, file=sys.stderr)
        if code or errors:
            raise SystemExit(code or 1)


if __name__ == "__main__":
    main()
