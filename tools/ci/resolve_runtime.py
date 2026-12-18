#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve candidate runtime declarations before creating the CI environment.

Resolution uses only the standard library and Git; it must not import setup.py,
GR, torch, or vLLM from a previously cached environment. NPU runners must supply
the native runtime in the selected base Python; this tool does not install it.
Installed GR version comparison uses packaging after environment preparation.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
import platform
import runpy
import subprocess
import sys
import tomllib
from email.parser import Parser
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GUARDS = {
    "vllm": "SUPPORTED_VLLM_VERSION",
}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def literal(path: Path, name: str) -> str:
    values = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            values.append(node.value)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
            and node.value is not None
        ):
            values.append(node.value)
    if len(values) != 1 or not isinstance(values[0], ast.Constant):
        raise ValueError(f"{path}: expected one literal assignment to {name}")
    value = values[0].value
    if not isinstance(value, str):
        raise TypeError(f"{path}: {name} must be a version string")
    release, separator, suffix = value.partition("rc")
    if not separator:
        release, separator, suffix = value.partition(".post")
    parts = release.split(".")
    digit_parts = [*parts, suffix] if separator else parts
    if len(parts) != 3 or not all(part.isascii() and part.isdecimal() for part in digit_parts):
        raise ValueError(f"{path}: {name} must be a release, rc or post-release version literal")
    return value


def declarations(repo: Path, device: str) -> dict[str, str]:
    packages = ("vllm",)
    guard_source = repo / "vllm_gr/platforms/compat.py"
    prefix = ""
    if not guard_source.is_file() or GUARDS["vllm"] not in guard_source.read_text(encoding="utf-8"):
        # Earlier A/B baselines may have provider compatibility code but
        # still declare their built-in version pins in _env_check.py.
        guard_source = repo / "vllm_gr/_env_check.py"
        prefix = "_"
    guards = {package: literal(guard_source, prefix + GUARDS[package]) for package in packages}
    base = literal(repo / "setup.py", "VLLM_GR_BASE_VERSION")
    config = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))
    # Older A/B baseline revisions still declare a TOML fallback. Validate it
    # when present; current builds keep the single fallback in setup.py.
    scm_fallback = config.get("tool", {}).get("setuptools_scm", {}).get("fallback_version", base)
    cuda_lines = [
        line.split("#", 1)[0].strip()
        for line in (repo / "requirements/cuda.txt").read_text(encoding="utf-8").splitlines()
    ]
    pins = [line for line in cuda_lines if line.lower().startswith("vllm")]
    if base != guards["vllm"] or scm_fallback != base or pins != [f"vllm=={base}"]:
        raise ValueError("vLLM guard, CUDA pin, GR base and SCM fallback versions must agree")
    _check_version_fallback(repo, base)
    expected = {"vllm": base, "vllm-gr": package_version(repo, base)}
    if device == "npu":
        npu_pins = _read_exact_pins(repo / "requirements/npu.txt", ("vllm", "torch", "torch-npu"))
        overlay_pins = _read_exact_pins(
            repo / "docker/ascend/runtime-constraints.txt", ("triton", "triton-ascend", "numpy")
        )
        if npu_pins["vllm"] != base:
            raise ValueError("Native NPU vLLM pin must agree with the vLLM guard and GR base")
        expected.update(npu_pins)
        expected.update(overlay_pins)
    return expected


def _read_exact_pins(path: Path, names: tuple[str, ...]) -> dict[str, str]:
    lines = [
        line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()
    ]
    pins = {}
    for name in names:
        prefix = name + "=="
        matches = [line.removeprefix(prefix) for line in lines if line.startswith(prefix)]
        if len(matches) != 1 or not matches[0]:
            raise ValueError(f"{path}: expected one exact pin for {name}")
        pins[name] = matches[0]
    return pins


def package_version(repo: Path, base: str) -> str:
    """Read the build's version source without executing the target checkout."""
    tree = ast.parse((repo / "setup.py").read_text(encoding="utf-8"))
    uses_scm = any(
        isinstance(node, ast.keyword)
        and node.arg == "version_scheme"
        and isinstance(node.value, ast.Name)
        and node.value.id == "_release_version"
        for node in ast.walk(tree)
    )
    # Inspect the source contract because A/B baselines may use either older scheme.
    uses_checkout_version = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "checkout_version"
        for node in ast.walk(tree)
    )
    overrides = ["VLLM_GR_VERSION_OVERRIDE"]
    if uses_scm or uses_checkout_version:
        overrides += [
            "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_GR",
            "SETUPTOOLS_SCM_PRETEND_VERSION",
        ]
    for name in overrides:
        if value := os.environ.get(name):
            return value.strip().lstrip("vV").partition("+")[0]
    # Historical A/B baselines selected the declared base even at a Git tag.
    if not (uses_scm or uses_checkout_version):
        return base
    metadata = repo / "PKG-INFO"
    if metadata.is_file():
        version = Parser().parsestr(metadata.read_text(encoding="utf-8"))["Version"]
        if not version:
            raise ValueError("sdist PKG-INFO is missing its Version")
        return version.partition("+")[0]
    if uses_checkout_version:
        # Load the resolver's own helper, never Python code from the candidate tree.
        helper = ROOT / "tools/packaging/git_version.py"
        checkout_version = runpy.run_path(str(helper))["checkout_version"]
        return str(checkout_version(repo, base))
    # Accept a checkout or linked worktree, but do not inherit a parent's Git
    # metadata when resolving an exported source directory.
    if not (repo / ".git").exists():
        return base
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "describe",
            "--dirty",
            "--tags",
            "--long",
            "--abbrev=40",
            "--match",
            "*[0-9]*",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode or result.stdout.strip().endswith("-dirty"):
        return base
    tag, distance, _ = result.stdout.strip().rsplit("-", 2)
    if distance != "0":
        return base
    # SCM accepts an optional project-name prefix and ignores tag-local data.
    prefix, separator, version = tag.partition("+")[0].rpartition("-")
    if not (
        separator
        and all(char.isalnum() or char in "_-" for char in prefix)
        and version.lstrip("vV")[:1].isdigit()
    ):
        version = tag.partition("+")[0]
    return version.lstrip("vV")


def _check_version_fallback(repo: Path, base: str) -> None:
    """Pin ``vllm_gr/version.py``'s source-tree fallback to the declared base.

    ``version.py`` carries the same version twice (the warning text and the
    ``__version__`` fallback) for development installs that have no
    ``_version.py``.  It is not otherwise derived from ``setup.py``, so without
    this check a tree can build a wheel advertising a different version than
    the one every other declaration agrees on.
    """
    path = repo / "vllm_gr/version.py"
    if not path.is_file():
        return
    # The fallback lives inside the ``except ImportError`` handler, so walk the
    # whole tree rather than only module-level statements.
    found = {
        node.value.value
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }
    if not found:
        raise ValueError(f"{path}: no literal __version__ fallback found")
    if found != {base}:
        raise ValueError(
            f"{path}: source-tree fallback version {sorted(found)} does not match "
            f"the declared base {base}"
        )


def source_digest(repo: Path) -> str:
    names = (
        "setup.py",
        "pyproject.toml",
        "vllm_gr/_env_check.py",
        "vllm_gr/platforms/compat.py",
        "vllm_gr/platforms/npu/backend/runtime/runtime.py",
        "docker/ascend/runtime-constraints.txt",
        "vllm_gr/version.py",
        "tools/ci/resolve_runtime.py",
        "tools/packaging/git_version.py",
        ".pre-commit-config.yaml",
    )
    paths = {
        name: (
            Path(__file__).resolve()
            if name == "tools/ci/resolve_runtime.py" and not (repo / name).is_file()
            else repo / name
        )
        for name in names
    }
    paths.update(
        {
            str(path.relative_to(repo)): path
            for path in (repo / "requirements").rglob("*")
            if path.is_file()
        }
    )
    # Synthetic fixtures (and pre-upgrade commits) may not carry every file;
    # digest whatever this tree actually has.
    digests = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in paths.items()
        if path.is_file()
    }
    return digest(digests)


def inventory() -> dict[str, str]:
    return {
        str(dist.metadata["Name"]).lower().replace("_", "-"): metadata.version(
            dist.metadata["Name"]
        )
        for dist in metadata.distributions()
    }


def check_versions(expected: dict[str, str], installed: dict[str, str]) -> list[str]:
    def matches(name: str, expected_version: str) -> bool:
        actual = installed.get(name, "")
        if name.replace("_", "-") == "vllm-gr":
            # Only verification needs PEP 440 normalization. Resolution runs
            # before build dependencies are installed and records the raw source.
            from packaging.version import InvalidVersion, Version

            try:
                observed = Version(actual)
                wanted = Version(expected_version)
                if wanted.local is None:
                    return observed.public == wanted.public
                # The source identity includes the commit. The wheel may
                # append its build target to that same local version.
                return observed == wanted or any(
                    observed == Version(f"{wanted}.{device}") for device in ("cpu", "npu")
                )
            except InvalidVersion:
                return False
        return actual.partition("+")[0] == expected_version

    return [
        f"{name}: expected {version}, found {installed.get(name, 'not installed')}"
        for name, version in expected.items()
        if not matches(name, version)
    ]


def _native_npu_identity_errors(expected: dict[str, str], installed: dict[str, str]) -> list[str]:
    errors = []
    if "vllm-ascend" in installed:
        errors.append("the native NPU runtime must not install vllm-ascend")
    for name, suffix in (("vllm", "+empty"), ("torch", "+cpu")):
        target = expected[name] + suffix
        if installed.get(name) != target:
            errors.append(f"{name}: expected native build {target}, found {installed.get(name)}")
    return errors


def resolve(repo: Path, device: str) -> dict[str, Any]:
    device = "cuda" if device == "gpu" else device
    spec: dict[str, Any] = {
        "schema": 1,
        "device": device,
        "expected": declarations(repo, device),
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "os": platform.system(),
        "architecture": platform.machine(),
        "dependency_sha256": source_digest(repo),
    }
    if device == "npu":
        # Inherited packages are part of the cache identity, not an implicit
        # dependency on whichever runtime image happens to host a later job.
        spec["base_packages"] = inventory()
        required = {
            name: version for name, version in spec["expected"].items() if name != "vllm-gr"
        }
        errors = check_versions(required, spec["base_packages"])
        errors.extend(_native_npu_identity_errors(required, spec["base_packages"]))
        if errors:
            raise ValueError("NPU runner image is not ready: " + "; ".join(errors))
    spec["cache_key"] = (
        f"gr-runtime-v1-{device}-{spec['os']}-{spec['architecture']}"
        f"-py{spec['python']}-vllm{spec['expected']['vllm']}-{digest(spec)}"
    )
    return spec


def check_origin(
    module: str, origin: Path, repo: Path, prefixes: list[Path], *, npu: bool = False
) -> str | None:
    if module == "vllm_gr":
        if origin != repo / "vllm_gr/__init__.py":
            return f"vllm_gr must import from {repo}, found {origin}"
    elif not any(origin.is_relative_to(prefix) for prefix in prefixes):
        # A native source build may be editable. Match its PEP 610 metadata.
        if npu and module == "vllm":
            dist = metadata.distribution(module.replace("_", "-"))
            if any(Path(dist.locate_file("")).resolve().is_relative_to(p) for p in prefixes):
                direct = json.loads(dist.read_text("direct_url.json") or "{}")
                if (
                    direct.get("dir_info", {}).get("editable") is True
                    and origin.parts[-2:] == (module, "__init__.py")
                    and direct.get("url") == origin.parent.parent.as_uri()
                ):
                    return None
        return f"{module} imports outside the runtime prefixes: {origin}"
    return None


def verify(repo: Path, spec: dict[str, Any], venv: Path) -> dict[str, Any]:
    installed = inventory()
    report: dict[str, Any] = {
        "spec": spec,
        "executable": sys.executable,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "repo": str(repo),
        "packages": installed,
        "modules": {},
        "module_versions": {},
        "errors": [],
    }
    errors: list[str] = report["errors"]
    revision = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    report["revision"] = revision.stdout.strip() if revision.returncode == 0 else None
    if Path(sys.prefix).resolve() != venv:
        errors.append(f"expected Python prefix {venv}, found {sys.prefix}")
    for key, value in {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "os": platform.system(),
        "architecture": platform.machine(),
    }.items():
        if value != spec[key]:
            errors.append(f"{key} differs from the environment cache identity")
    if source_digest(repo) != spec["dependency_sha256"]:
        errors.append("runtime declarations changed after cache resolution")
    errors.extend(check_versions(spec["expected"], installed))
    if spec["device"] == "npu":
        errors.extend(_native_npu_identity_errors(spec["expected"], installed))
    report["distributions"] = {
        name: str(metadata.distribution(name).locate_file(""))
        for name in (*spec["expected"], "torch", "triton", "torch-npu")
        if name in installed
    }
    modules = ["vllm_gr", "vllm", "torch", "triton"]
    prefixes = [venv]
    if spec["device"] == "npu":
        prefixes.append(Path(sys.base_prefix).resolve())
        modules.append("torch_npu")
    # Fail before importing an unsupported runtime, while still saving versions.
    if not errors:
        for name in modules:
            try:
                module = importlib.import_module(name)
                origin = Path(module.__file__ or "").resolve()
                report["modules"][name] = str(origin)
                module_version = str(getattr(module, "__version__", "unknown"))
                report["module_versions"][name] = module_version
                if name in ("vllm", "vllm_gr"):
                    errors.extend(
                        check_versions(
                            {name: spec["expected"][name.replace("_", "-")]},
                            {name: module_version},
                        )
                    )
                if name == "vllm_gr":
                    from packaging.version import Version

                    if Version(module_version) != Version(installed["vllm-gr"]):
                        errors.append(
                            "vllm_gr module/distribution version mismatch: "
                            f"{module_version} != {installed['vllm-gr']}"
                        )
                error = check_origin(name, origin, repo, prefixes, npu=spec["device"] == "npu")
                if error:
                    errors.append(error)
            except Exception as exc:  # noqa: BLE001 - archive native runtime import failures
                errors.append(f"cannot import {name}: {exc}")
        if not errors:
            try:
                if spec["device"] == "npu":
                    from vllm_gr.platforms import get_current_gr_platform
                    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform

                    integration = get_current_gr_platform()
                    if not isinstance(integration, AscendGRPlatform):
                        raise RuntimeError("Expected the independent GR NPU platform")
                    report["ascend"] = integration.check_environment()
                else:
                    platforms = importlib.import_module("vllm.platforms")
                    report["platform"] = str(platforms.current_platform.device_type)
                    if report["platform"] != "cuda":
                        errors.append(f"expected CUDA platform, found {report['platform']}")
                torch = importlib.import_module("torch")
                report["torch_cuda"] = torch.version.cuda
            except Exception as exc:  # noqa: BLE001 - archive vendor platform initialization failures
                errors.append(f"runtime platform check failed: {exc}")
    report["installed_sha256"] = digest(installed)
    report["ok"] = not errors
    return report


def append_values(path: Path | None, values: dict[str, str]) -> None:
    if path is not None:
        with path.open("a", encoding="utf-8") as stream:
            for key, value in values.items():
                if "\n" in value or "\r" in value:
                    raise ValueError(f"multiline value for {key}")
                stream.write(f"{key}={value}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("resolve", "verify"))
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("gpu", "cuda", "npu"))
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--venv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--github-output", type=Path)
    parser.add_argument("--github-env", type=Path)
    parser.add_argument("--cache-root", type=Path)
    args = parser.parse_args()
    report: dict[str, Any]
    try:
        if args.command == "resolve":
            if not args.device:
                raise ValueError("resolve requires --device")
            spec = resolve(args.repo.resolve(), args.device)
            report = {"ok": True, **spec}
            append_values(args.github_output, {"cache-key": spec["cache_key"]})
            append_values(
                args.github_env,
                {
                    "VLLM_GR_TARGET_DEVICE": spec["device"],
                    "CI_VLLM_REQUIREMENT": f"vllm=={spec['expected']['vllm']}",
                },
            )
            if spec["device"] == "npu":
                append_values(args.github_env, {"VLLM_PLUGINS": "vllm_gr,vllm_gr_ascend"})
        else:
            if not args.spec or not args.venv:
                raise ValueError("verify requires --spec and --venv")
            spec = json.loads(args.spec.read_text(encoding="utf-8"))
            report = verify(args.repo.resolve(), spec, args.venv.resolve())
            if report["ok"] and args.cache_root:
                cache = args.cache_root.resolve() / spec["cache_key"] / report["installed_sha256"]
                append_values(
                    args.github_env,
                    {
                        name: str(cache / subdir)
                        for name, subdir in {
                            "VLLM_CACHE_ROOT": "vllm",
                            "TORCHINDUCTOR_CACHE_DIR": "inductor",
                            "TRITON_CACHE_DIR": "triton",
                        }.items()
                    },
                )
    except (OSError, ValueError, TypeError, KeyError, SyntaxError) as exc:
        report = {"ok": False, "errors": [str(exc)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not report["ok"]:
        print("; ".join(report["errors"]), file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
