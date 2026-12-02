# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Verify the independent Ascend sdist and wheel without an NPU runtime."""

import configparser
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from email.parser import BytesParser
from importlib import metadata
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import (
    canonicalize_name,
    parse_sdist_filename,
    parse_wheel_filename,
)

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "plugins/ascend"
PACKAGE = "vllm_gr_ascend"
ENTRY_POINTS = {
    ("vllm.platform_plugins", PACKAGE): f"{PACKAGE}:register",
    ("vllm_gr.platform_plugins", PACKAGE): f"{PACKAGE}:register_gr",
}
RUNTIME_REQUIREMENTS = {
    Requirement("vllm==0.34.0"),
    Requirement("torch==2.10.0"),
    Requirement("torch-npu==2.10.0.post7"),
}


def requirements(values: list[str]) -> set[Requirement]:
    result = {Requirement(value) for value in values}
    if not RUNTIME_REQUIREMENTS <= result:
        raise SystemExit(f"Incorrect Ascend runtime requirements: {result}")
    if any(canonicalize_name(req.name) == "vllm-ascend" for req in result):
        raise SystemExit("Independent Ascend distribution depends on vllm-ascend")
    return result


def main() -> None:
    project = tomllib.loads((PLUGIN / "pyproject.toml").read_text())["project"]
    (wheel,) = (PLUGIN / "dist").glob("*.whl")
    (sdist,) = (PLUGIN / "dist").glob("*.tar.gz")
    name, version, _, _ = parse_wheel_filename(wheel.name)
    if name != "vllm-gr-ascend" or parse_sdist_filename(sdist.name) != (name, version):
        raise SystemExit(f"Independent distribution identity differs: {sdist.name}, {wheel.name}")

    # Check the explicit plugin source package, including uncommitted modules,
    # rather than comparing only what setuptools placed in both archives.
    source = PLUGIN / "src" / PACKAGE
    package_files = {
        f"{PACKAGE}/{path.relative_to(source).as_posix()}"
        for path in source.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.relative_to(source).parts
        and path.suffix not in {".pyc", ".pyo"}
    }
    if f"{PACKAGE}/__init__.py" not in package_files:
        raise SystemExit("Ascend source package is missing")

    root_name = sdist.name.removesuffix(".tar.gz")
    with tarfile.open(sdist) as archive:
        sdist_files = {member.name for member in archive.getmembers() if member.isfile()}
        expected = {f"{root_name}/{path}" for path in ("pyproject.toml", "LICENSE", "NOTICE")} | {
            f"{root_name}/src/{path}" for path in package_files
        }
        if expected - sdist_files:
            raise SystemExit(f"Missing sdist files: {sorted(expected - sdist_files)}")
        with archive.extractfile(f"{root_name}/PKG-INFO") as member:
            info = BytesParser().parsebytes(member.read())
        if canonicalize_name(info["Name"]) != name or info["Version"] != str(version):
            raise SystemExit("Unexpected Ascend sdist PKG-INFO identity")
        source_requirements = requirements(info.get_all("Requires-Dist", []))

    with ZipFile(wheel) as archive:
        files = {path for path in archive.namelist() if not path.endswith("/")}
        actual = {path for path in files if path.startswith(f"{PACKAGE}/")}
        if actual != package_files:
            raise SystemExit(
                f"Only in wheel: {sorted(actual - package_files)}\n"
                f"Missing from wheel: {sorted(package_files - actual)}"
            )
        if any(path.startswith(("vllm_ascend/", "vllm_gr/")) for path in files):
            raise SystemExit("Ascend wheel bundles the legacy backend or shared core")
        (info_path,) = (path for path in files if path.endswith(".dist-info/METADATA"))
        info = BytesParser().parsebytes(archive.read(info_path))
        if canonicalize_name(info["Name"]) != name or info["Version"] != str(version):
            raise SystemExit("Unexpected Ascend wheel METADATA identity")
        if requirements(info.get_all("Requires-Dist", [])) != source_requirements:
            raise SystemExit("Ascend wheel and sdist requirements differ")
        if source_requirements != requirements(project["dependencies"]):
            raise SystemExit("Ascend distribution and pyproject requirements differ")
        info_dir = info_path.removesuffix("/METADATA")
        parser = configparser.ConfigParser()
        parser.read_string(archive.read(f"{info_dir}/entry_points.txt").decode())
        actual_entries = {
            (group, key): value
            for group in parser.sections()
            for key, value in parser[group].items()
        }
        if actual_entries != ENTRY_POINTS:
            raise SystemExit(f"Incorrect Ascend wheel entry points: {actual_entries}")
        for filename in ("LICENSE", "NOTICE"):
            if f"{info_dir}/licenses/{filename}" not in files:
                raise SystemExit(f"Missing Ascend wheel license file: {filename}")

    # Install only the plugin archive into a temporary target. Reading its
    # installed metadata requires neither vLLM nor TorchNPU and starts no device.
    with tempfile.TemporaryDirectory() as installed:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--target",
                installed,
                str(wheel),
            ],
            check=True,
        )
        (dist,) = metadata.distributions(path=[installed], name="vllm-gr-ascend")
        if {(ep.group, ep.name): ep.value for ep in dist.entry_points} != ENTRY_POINTS:
            raise SystemExit("Installed Ascend plugin entry points differ from wheel")
        if not dist.locate_file(f"{PACKAGE}/__init__.py").is_file():
            raise SystemExit("Installed Ascend plugin package is missing")
    print(
        f"Verified {len(package_files)} Ascend package files and both plugin entry points in {wheel.name}"
    )


if __name__ == "__main__":
    main()
