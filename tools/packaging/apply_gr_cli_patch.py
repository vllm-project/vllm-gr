# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Apply the matching GR CLI patch to the active vLLM installation."""

import os
import subprocess
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path


def apply_cli_patch(vllm_root: Path, patch: Path) -> None:
    # A wheel may be inside a virtualenv nested in an unrelated Git checkout.
    # Stop Git searching above the package root for paths relative to the diff.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(vllm_root.parent)}
    command = ["git", "-C", str(vllm_root), "apply"]
    reverse = subprocess.run(
        [*command, "--reverse", "--check", str(patch)], env=env, stderr=subprocess.DEVNULL
    )
    if reverse.returncode:
        subprocess.run([*command, str(patch)], env=env, check=True)


if __name__ == "__main__":
    spec = find_spec("vllm")
    if spec is None or spec.origin is None:
        raise SystemExit("Cannot locate the active vLLM package")
    public_version = version("vllm").partition("+")[0]
    patch_dir = Path(__file__).resolve().parents[2] / "docs/cli/patches"
    apply_cli_patch(
        Path(spec.origin).resolve().parents[1], patch_dir / f"vllm-{public_version}-gr-cli.patch"
    )
