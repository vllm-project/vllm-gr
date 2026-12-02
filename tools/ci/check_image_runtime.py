# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check Dockerfile contracts and retain the base runtime across CI installs."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
from importlib import metadata
from pathlib import Path
from typing import Any

from tools.ci import resolve_runtime as runtime

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECORD = Path("/opt/vllm-gr-ci-runtime.json")


def expected_versions(repo: Path, device: str) -> dict[str, str]:
    source = repo / "vllm_gr/platforms/compat.py"
    packages = tuple(runtime.GUARDS) if device == "npu" else ("vllm",)
    return {name: runtime.literal(source, runtime.GUARDS[name]) for name in packages}


def fingerprints(device: str) -> dict[str, dict[str, str]]:
    names = (
        ["vllm", "torch", "triton-ascend", "vllm-ascend", "torch-npu"]
        if device == "npu"
        else ["vllm", "torch", "triton"]
    )
    result = {}
    for name in names:
        dist = metadata.distribution(name)
        record = dist.read_text("RECORD")
        if not record:
            raise ValueError(f"{name}: installed wheel RECORD is required for CI identity")
        result[name] = {
            "version": dist.version,
            "record_sha256": hashlib.sha256(record.encode()).hexdigest(),
        }
    return result


def inspect_runtime(repo: Path, device: str) -> dict[str, Any]:
    expected = expected_versions(repo, device)
    image = runtime.docker_runtime(repo, device, expected)
    if not image:
        raise ValueError("CI image verification requires its Dockerfile")
    errors = runtime.check_versions(expected, runtime.inventory())
    if errors:
        raise ValueError("; ".join(errors))
    return {
        "schema": 1,
        "device": device,
        "docker": image,
        "packages": fingerprints(device),
        "python": platform.python_version(),
        "architecture": platform.machine(),
    }


def check_device(device: str) -> dict[str, str]:
    torch = importlib.import_module("torch")
    if device == "npu":
        importlib.import_module("torch_npu")
        environment = importlib.import_module("vllm_gr.platforms.ascend.environment")
        environment.check_ascend_environment(require_npu_platform=True)
        if not torch.npu.is_available():
            raise ValueError("Ascend device is unavailable")
        importlib.import_module("custom_ops_lib")
    else:
        platforms = importlib.import_module("vllm.platforms")
        if platforms.current_platform.device_type != "cuda" or not torch.cuda.is_available():
            raise ValueError("CUDA device is unavailable")
        importlib.import_module("vllm._C_stable_libtorch")
    names = ["vllm", "vllm_gr", "torch", "triton"]
    return {name: str(importlib.import_module(name).__file__) for name in names}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("config", "record", "verify"))
    parser.add_argument("--device", choices=("cuda", "npu", "all"), required=True)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--record", type=Path, default=DEFAULT_RECORD)
    parser.add_argument("--require-device", action="store_true")
    parser.add_argument(
        "--base-image", help="Actual Docker build argument; must match the Dockerfile"
    )
    args = parser.parse_args()
    try:
        if args.command == "config":
            for device in ("cuda", "npu") if args.device == "all" else (args.device,):
                image = runtime.docker_runtime(
                    args.repo, device, runtime.declarations(args.repo, device)
                )
                if not image:
                    raise ValueError(f"Missing {device} Dockerfile")
                print(json.dumps({"device": device, **image}, sort_keys=True))
            return 0
        if args.device == "all":
            raise ValueError("record/verify require a single device")
        observed = inspect_runtime(args.repo, args.device)
        if args.base_image is not None and args.base_image != observed["docker"]["reference"]:
            raise ValueError("BASE_IMAGE override differs from the checked-in Dockerfile")
        if args.command == "record":
            args.record.write_text(json.dumps(observed, indent=2) + "\n", encoding="utf-8")
        else:
            recorded = json.loads(args.record.read_text(encoding="utf-8"))
            if recorded != observed:
                raise ValueError(
                    "CI runtime differs from its base-image record; rebuild the matching image"
                )
            if args.require_device:
                observed["origins"] = check_device(args.device)
        print(json.dumps(observed, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"CI runtime check failed: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
