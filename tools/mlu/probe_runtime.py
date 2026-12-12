# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Collect P0 evidence from a prepared native MLU runtime."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import os
import platform
import sys
from collections.abc import Callable
from importlib import metadata
from typing import Any

RUNTIMES = {
    "torch": ("torch",),
    "torch_mlu": ("torch-mlu", "byted-torch-mlu"),
    "vllm": ("vllm",),
    "vllm_mlu": ("vllm-mlu",),
}
TARGET_RELEASE_VERSIONS = {"torch": "2.14.0"}
TARGET_BUILD_VERSIONS = {
    "torch_mlu": "1.35.1+torch2.14.0",
    "vllm": "0.33.0+mlu0.18.0.pt214",
    "vllm_mlu": "0.18.0+vllm0.33.0.pt214",
}
TARGET_VENDOR_DEPENDENCIES = {
    "torch-mlu-ops": "1.15.1+torch2.14.0",
    "triton": "3.4.0+mlu2.1.4",
}
NATIVE_ABI = {
    "engine_core": (
        "vllm.v1.engine.core:EngineCore",
        ("__init__", "step_with_batch_queue", "_initialize_kv_caches", "shutdown"),
    ),
    "scheduler": (
        "vllm.v1.core.sched.scheduler:Scheduler",
        ("add_request", "schedule", "update_from_output", "finish_requests"),
    ),
    "executor": (
        "vllm.v1.executor.abstract:Executor",
        (
            "execute_model",
            "sample_tokens",
            "collective_rpc",
            "determine_available_memory",
            "get_kv_cache_specs",
            "get_supported_kv_cache_layouts",
            "set_kv_cache_layout",
        ),
    ),
    "kv_cache_manager": (
        "vllm.v1.core.kv_cache_manager:KVCacheManager",
        ("allocate_slots", "get_computed_blocks", "cache_blocks", "free"),
    ),
    "attention_selector": (
        "vllm.v1.attention.selector",
        ("get_attn_backend", "_cached_get_attn_backend"),
    ),
}
VENDOR_ABI = {
    "worker": (
        "__init__",
        "init_device",
        "load_model",
        "determine_available_memory",
        "get_kv_cache_spec",
        "execute_model",
        "sample_tokens",
        "shutdown",
    ),
    "runner": (
        "__init__",
        "_prepare_inputs",
        "prepare_inputs",
        "add_requests",
        "load_model",
        "profile_run",
        "get_kv_cache_spec",
        "initialize_kv_cache",
        "execute_model",
        "sample_tokens",
    ),
    "attention": (
        "get_builder_cls",
        "get_impl_cls",
        "get_kv_cache_shape",
        "get_kv_cache_stride_order",
        "supported_kv_cache_layouts",
    ),
}


def error_record(error: Exception) -> dict[str, str]:
    return {"status": "error", "exception": type(error).__name__, "message": str(error)}


def distribution_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def read_runtimes() -> tuple[dict[str, Any], dict[str, Any]]:
    modules = {}
    reports = {}
    for name, distribution_names in RUNTIMES.items():
        distributions = {dist: distribution_version(dist) for dist in distribution_names}
        try:
            module = importlib.import_module(name)
        except Exception as error:  # noqa: BLE001 - Record vendor import diagnostics.
            report: dict[str, Any] = error_record(error)
        else:
            modules[name] = module
            version = getattr(module, "__version__", None)
            report = {
                "status": "imported",
                "file": getattr(module, "__file__", None),
                "module_version": str(version) if version is not None else None,
            }
        reports[name] = {**report, "distributions": distributions}
    return modules, reports


def check_runtime_versions(runtimes: dict[str, Any]) -> dict[str, bool]:
    checks = {}
    for name, target in TARGET_RELEASE_VERSIONS.items():
        runtime = runtimes[name]
        versions = {version for version in runtime["distributions"].values() if version is not None}
        if runtime.get("module_version") is not None:
            versions.add(runtime["module_version"])
        checks[name] = (
            runtime["status"] == "imported"
            and bool(versions)
            and all(version.split("+", 1)[0] == target for version in versions)
        )
    for name, target in TARGET_BUILD_VERSIONS.items():
        runtime = runtimes[name]
        # The exact vendor builds are identified by the distribution metadata.
        # Module attributes may only expose the upstream release version.
        # Additional distribution names are collected for diagnostics. Torch-MLU
        # qualification requires the canonical distribution metadata.
        distribution = RUNTIMES[name][0]
        checks[name] = (
            runtime["status"] == "imported" and runtime["distributions"].get(distribution) == target
        )
    return checks


def qualified_name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def signatures(obj: Any, names: tuple[str, ...]) -> dict[str, Any]:
    result = {}
    for name in names:
        try:
            member = getattr(obj, name)
        except AttributeError:
            result[name] = {"status": "missing"}
            continue
        try:
            result[name] = {
                "status": "observed",
                "signature": str(inspect.signature(member)),
                "module": getattr(member, "__module__", None),
            }
        except (TypeError, ValueError) as error:
            result[name] = error_record(error)
    return result


def inspect_symbol(symbol: str, members: tuple[str, ...]) -> dict[str, Any]:
    module_name, _, qualname = symbol.partition(":")
    try:
        module = obj = importlib.import_module(module_name)
        if qualname:
            for name in qualname.split("."):
                obj = getattr(obj, name)
            if not inspect.isclass(obj):
                raise TypeError(f"{symbol} must resolve to a class")
        return {
            "status": "observed",
            "symbol": symbol,
            "file": getattr(module, "__file__", None),
            "signatures": signatures(obj, members),
        }
    except Exception as error:  # noqa: BLE001 - Record vendor symbol resolution diagnostics.
        return {"symbol": symbol, **error_record(error)}


def inspect_platform() -> dict[str, Any]:
    try:
        platforms = importlib.import_module("vllm.platforms")
        native = platforms.current_platform
        cls = type(native)
        return {
            "status": "observed",
            "device_type": native.device_type,
            "class": qualified_name(cls),
            "lineage": [qualified_name(base) for base in cls.__mro__],
            "file": getattr(inspect.getmodule(cls), "__file__", None),
            "signatures": signatures(
                cls, ("check_and_update_config", "get_attn_backend_cls", "set_device")
            ),
        }
    except Exception as error:  # noqa: BLE001 - Record native platform discovery diagnostics.
        return error_record(error)


def inspect_abi(args: argparse.Namespace, has_vllm: bool) -> dict[str, Any]:
    if not has_vllm:
        return {"status": "not_run", "reason": "vllm import failed"}
    result = {
        name: inspect_symbol(symbol, members) for name, (symbol, members) in NATIVE_ABI.items()
    }
    for name, members in VENDOR_ABI.items():
        symbol = getattr(args, name)
        result[name] = (
            inspect_symbol(symbol, members) if symbol is not None else {"status": "not_requested"}
        )
    return result


def fp32_logsumexp(torch: Any, device: Any) -> Any:
    logits = torch.tensor([[0.0, 1.0], [2.0, 2.0]], dtype=torch.bfloat16, device=device)
    return torch.logsumexp(logits.float(), dim=1)


def bool_mask_int32(torch: Any, device: Any) -> Any:
    token_ids = torch.tensor([6, 7, 8], dtype=torch.int32, device=device)
    valid = torch.tensor([True, False, True], dtype=torch.bool, device=device)
    return torch.where(valid, token_ids, torch.zeros_like(token_ids))


def bool_validity(torch: Any, device: Any) -> Any:
    token_ids = torch.tensor([6, -1, 8], dtype=torch.int32, device=device)
    return token_ids.ge(0)


def int64_lookup(torch: Any, device: Any) -> Any:
    keys = torch.tensor([1, (1 << 32) + 1, (2 << 32) + 1], dtype=torch.int64, device=device)
    queries = torch.tensor([(1 << 32) + 1, (2 << 32) + 2], dtype=torch.int64, device=device)
    return torch.searchsorted(keys, queries)


def gather_repeated_parents(torch: Any, device: Any) -> Any:
    suffixes = torch.tensor([[2, 3], [5, 7], [11, 13]], dtype=torch.bfloat16, device=device)
    parents = torch.tensor([2, 0, 2], dtype=torch.int64, device=device)
    return torch.index_select(suffixes, 0, parents)


def stable_sort(torch: Any, device: Any) -> Any:
    scores = torch.tensor([2.0, 2.0, 1.0, 2.0], dtype=torch.float32, device=device)
    return torch.argsort(scores, descending=True, stable=True)


def probe_operation(
    torch: Any,
    device: Any,
    operation: Callable[[Any, Any], Any],
    dtype: Any,
    expected: list[Any],
) -> dict[str, Any]:
    try:
        actual = operation(torch, device)
        if actual.device != device or actual.dtype != dtype:
            raise RuntimeError(f"expected {device} {dtype}, got {actual.device} {actual.dtype}")
        expected_cpu = torch.tensor(expected, dtype=dtype, device="cpu")
        actual_cpu = actual.cpu()
        finite = not actual_cpu.is_floating_point() or bool(torch.isfinite(actual_cpu).all())
        equal = finite and (
            torch.allclose(actual_cpu, expected_cpu, atol=1e-6, rtol=1e-6)
            if dtype == torch.float32
            else torch.equal(actual_cpu, expected_cpu)
        )
        values = actual_cpu.tolist()
        if not finite:
            values = repr(values)
        return {
            "status": "passed" if equal else "failed",
            "device": str(actual.device),
            "dtype": str(actual.dtype),
            "actual": values,
            "expected": expected,
        }
    except Exception as error:  # noqa: BLE001 - Record operator failures independently.
        return error_record(error)


def probe_device(torch: Any, index: int) -> dict[str, Any]:
    try:
        count = torch.mlu.device_count()
        if index >= count:
            raise RuntimeError(f"MLU device {index} is outside the {count} visible devices")
        device = torch.device(f"mlu:{index}")
        properties = torch.mlu.get_device_properties(device)
        operations = (
            (fp32_logsumexp, torch.float32, [math.log1p(math.e), 2 + math.log(2)]),
            (bool_mask_int32, torch.int32, [6, 0, 8]),
            (bool_validity, torch.bool, [True, False, True]),
            (int64_lookup, torch.int64, [1, 3]),
            (gather_repeated_parents, torch.bfloat16, [[11.0, 13.0], [2.0, 3.0], [11.0, 13.0]]),
            (stable_sort, torch.int64, [0, 1, 3, 2]),
        )
        results = {
            operation.__name__: probe_operation(torch, device, operation, dtype, expected)
            for operation, dtype, expected in operations
        }
        all_passed = all(result["status"] == "passed" for result in results.values())
        return {
            "status": "passed" if all_passed else "failed",
            "device": str(device),
            "visible_device_count": count,
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "operations": results,
        }
    except Exception as error:  # noqa: BLE001 - Record device initialization diagnostics.
        return error_record(error)


def probe_host_staging(torch: Any, index: int) -> dict[str, Any]:
    """Verify two independent receipts copied after their producer events."""
    try:
        count = torch.mlu.device_count()
        if not 0 <= index < count:
            raise RuntimeError(f"MLU device {index} is outside the {count} visible devices")
        device = torch.device(f"mlu:{index}")
        torch.mlu.set_device(device)
        producer = torch.mlu.Stream(device=device)
        copy_stream = torch.mlu.Stream(device=device)
        slots = []
        for slot in range(2):
            host = torch.empty(4, dtype=torch.int32, device="cpu", pin_memory=True)
            if not host.is_pinned():
                raise RuntimeError("MLU receipt staging did not allocate pinned host memory")
            produced = torch.mlu.Event()
            copied = torch.mlu.Event()
            with torch.mlu.stream(producer):
                source = torch.arange(4, dtype=torch.int32, device=device) + slot * 32
                produced.record(producer)
            with torch.mlu.stream(copy_stream):
                copy_stream.wait_event(produced)
                host.copy_(source, non_blocking=True)
                copied.record(copy_stream)
            # Keep the source allocation alive until the copy stream has consumed it.
            slots.append((source, host, produced, copied))

        results = []
        for slot, (_, host, _, copied) in enumerate(slots):
            copied.synchronize()
            expected = list(range(slot * 32, slot * 32 + 4))
            results.append({"slot": slot, "actual": host.tolist(), "expected": expected})
        passed = all(item["actual"] == item["expected"] for item in results)
        return {"status": "passed" if passed else "failed", "pinned": True, "slots": results}
    except Exception as error:  # noqa: BLE001 - Record stream and allocation diagnostics.
        return error_record(error)


def symbol_argument(value: str) -> str:
    module, colon, name = value.partition(":")
    if not colon or not all(part.isidentifier() for part in (*module.split("."), *name.split("."))):
        raise argparse.ArgumentTypeError("use MODULE:CLASS")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-digest", help="Container image digest from deployment metadata")
    parser.add_argument("--vllm-revision", help="Underlying vLLM source revision")
    parser.add_argument("--vendor-revision", help="Native MLU plugin source revision")
    parser.add_argument(
        "--source-archive-sha256", help="SHA-256 of the vendor source provenance archive"
    )
    for name in VENDOR_ABI:
        parser.add_argument(
            f"--{name}", type=symbol_argument, help=f"Native {name} as MODULE:CLASS"
        )
    parser.add_argument("--device-ops", action="store_true", help="Run small tensor checks on MLU")
    parser.add_argument("--host-staging", action="store_true", help="Check two pinned MLU receipts")
    parser.add_argument("--device-index", type=int, default=0, help="Logical MLU device index")
    args = parser.parse_args()
    if args.device_index < 0:
        parser.error("--device-index must be non-negative")
    return args


def collect_report(args: argparse.Namespace) -> dict[str, Any]:
    modules, runtimes = read_runtimes()
    native = inspect_platform() if "vllm" in modules else {"status": "not_run"}
    abi = inspect_abi(args, "vllm" in modules)
    device = {"status": "not_requested"}
    if args.device_ops:
        device = (
            probe_device(modules["torch"], args.device_index)
            if "torch" in modules and "torch_mlu" in modules
            else {"status": "not_run", "reason": "torch and torch_mlu imports are required"}
        )
    host_staging = {"status": "not_requested"}
    if args.host_staging:
        host_staging = (
            probe_host_staging(modules["torch"], args.device_index)
            if "torch" in modules and "torch_mlu" in modules
            else {"status": "not_run", "reason": "torch and torch_mlu imports are required"}
        )
    vendor_dependencies = {name: distribution_version(name) for name in TARGET_VENDOR_DEPENDENCIES}

    checks = {
        "python": sys.version_info[:2] == (3, 11),
        "native_mlu": native.get("device_type") == "mlu",
        **check_runtime_versions(runtimes),
        **{
            name: vendor_dependencies[name] == version
            for name, version in TARGET_VENDOR_DEPENDENCIES.items()
        },
    }
    if args.device_ops:
        checks["device_ops"] = device["status"] == "passed"
    if args.host_staging:
        checks["host_staging"] = host_staging["status"] == "passed"
    for name in VENDOR_ABI:
        if getattr(args, name) is not None:
            checks[f"{name}_symbol"] = abi.get(name, {}).get("status") == "observed"

    return {
        "schema_version": 1,
        "target": {
            "image_release": "v26.10.0",
            "python": "3.11",
            **TARGET_RELEASE_VERSIONS,
            **TARGET_BUILD_VERSIONS,
            **TARGET_VENDOR_DEPENDENCIES,
        },
        "supplied_provenance": {
            "image_digest": args.image_digest or None,
            "vllm_revision": args.vllm_revision or None,
            "vendor_revision": args.vendor_revision or None,
            "source_archive_sha256": args.source_archive_sha256 or None,
        },
        "observed_python": sys.version.split()[0],
        "python_executable": sys.executable,
        "system": {
            "os": platform.system(),
            "release": platform.release(),
            "arch": platform.machine(),
        },
        "runtimes": runtimes,
        "vendor_dependencies": vendor_dependencies,
        "native_platform": native,
        "abi": abi,
        "device_primitives": device,
        "host_staging": host_staging,
        "checks": checks,
        "not_exercised": [
            "native model load and generation",
            "EngineCore BatchQueue, receipts and retirement",
            "native attention and KV allocation",
            "intermediate tensor transfer profiling",
            "GR Beam readiness",
        ],
    }


def main() -> int:
    args = parse_args()
    stdout_fd = sys.stdout.fileno()
    sys.stdout.flush()
    with os.fdopen(os.dup(stdout_fd), "w", encoding="utf-8") as report_stream:
        # Keep stdout redirected through process exit so native libraries can
        # flush C stdio diagnostics even after the report has been written.
        os.dup2(sys.stderr.fileno(), stdout_fd)
        try:
            report = collect_report(args)
            output = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        except Exception as error:  # noqa: BLE001 - Keep the CLI report parseable on failure.
            report = {
                "schema_version": 1,
                "checks": {"probe": False},
                "probe_error": error_record(error),
            }
            output = json.dumps(report, indent=2, sort_keys=True)
        print(output, file=report_stream)
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
