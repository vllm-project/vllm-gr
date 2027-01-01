# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Record the installed CI runtime without importing accelerator packages."""

import argparse
import subprocess
import sys
from pathlib import Path


def record_dependencies(directory: Path, allowed_conflict: str | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    pip = [sys.executable, "-I", "-m", "pip"]
    for filename, args in (("freeze.txt", ["freeze", "--all"]), ("inspect.json", ["inspect"])):
        with (directory / filename).open("wb") as output:
            subprocess.run([*pip, *args], stdout=output, check=True)

    result = subprocess.run([*pip, "check"], stdout=subprocess.PIPE, text=True, check=False)
    print(result.stdout, end="")
    (directory / "check.txt").write_text(result.stdout, encoding="utf-8")
    if result.returncode == 1 and allowed_conflict and result.stdout.strip() == allowed_conflict:
        return
    result.check_returncode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-conflict")
    args = parser.parse_args()
    record_dependencies(Path("/opt/vllm-gr-dependencies"), args.allow_conflict)
