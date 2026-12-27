# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check the installed CUDA CI wheel from outside the checkout."""

import sysconfig
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement


def check_requirements(dist: metadata.Distribution) -> None:
    extras = ("dev", "grpc")
    missing = set(extras).difference(dist.metadata.get_all("Provides-Extra") or [])
    if missing:
        raise SystemExit(f"Missing vllm-gr extras: {sorted(missing)}")
    requirements = dist.requires
    if not requirements:
        raise SystemExit("No Requires-Dist in the installed vllm-gr wheel")
    for line in requirements:
        req = Requirement(line)
        if req.marker is not None and not any(
            req.marker.evaluate({"extra": extra}) for extra in ("", *extras)
        ):
            continue
        try:
            installed = metadata.version(req.name)
        except metadata.PackageNotFoundError:
            raise SystemExit(f"Missing dependency: {req}") from None
        if not req.specifier.contains(installed, prereleases=True):
            raise SystemExit(f"Expected {req}, found {installed}")


def main() -> None:
    dist = metadata.distribution("vllm-gr")
    check_requirements(dist)

    import vllm_gr

    origin = Path(vllm_gr.__file__).resolve()
    expected = Path(dist.locate_file("vllm_gr/__init__.py")).resolve()
    roots = {Path(sysconfig.get_path(key)).resolve() for key in ("purelib", "platlib")}
    if origin != expected or not any(origin.is_relative_to(root) for root in roots):
        raise SystemExit(f"Unexpected vllm_gr import: {origin}, expected {expected} in {roots}")
    # version.py can fall back to the same base version as a wheel built without .git.
    try:
        from vllm_gr._version import __version__ as generated_version
    except ImportError as exc:
        raise SystemExit(f"Cannot import generated vllm_gr._version: {exc}") from exc
    if generated_version != dist.version:
        raise SystemExit(f"Generated version {generated_version} != wheel version {dist.version}")
    if vllm_gr.__version__ != dist.version:
        raise SystemExit(f"GR module version {vllm_gr.__version__} != wheel version {dist.version}")
    print(f"Verified vllm-gr {dist.version} with dev and grpc from {origin}")


if __name__ == "__main__":
    main()
