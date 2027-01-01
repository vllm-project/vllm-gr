# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CI image reports must preserve the pip check gate."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.packaging.record_ci_dependencies import record_dependencies

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_image_dependency_reports(tmp_path: Path) -> None:
    # Run pip against a small, offline virtualenv. The caller may have plugins
    # and accelerator packages on PYTHONPATH that are absent from the image.
    env = tmp_path / "runtime"
    subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    output = tmp_path / "reports"
    with patch.object(sys, "executable", str(python)):
        record_dependencies(output)
    packages = json.loads((output / "inspect.json").read_bytes())["installed"]
    pip = next(p["metadata"] for p in packages if p["metadata"]["name"] == "pip")
    assert f"pip=={pip['version']}" in (output / "freeze.txt").read_text().splitlines()
    assert (output / "check.txt").read_text().strip() == "No broken requirements found."


def test_image_dependency_exception_is_exact(tmp_path: Path) -> None:
    allowed = "one known conflict"
    with patch("subprocess.run") as run:
        result = subprocess.CompletedProcess(["pip", "check"], 1, stdout=allowed + "\n")
        run.return_value = result
        record_dependencies(tmp_path, allowed)
        assert (tmp_path / "check.txt").read_text() == result.stdout
        with pytest.raises(subprocess.CalledProcessError):
            record_dependencies(tmp_path)
        result.stdout += "another conflict\n"
        with pytest.raises(subprocess.CalledProcessError):
            record_dependencies(tmp_path, allowed)
        result.stdout = allowed
        result.returncode = 2
        with pytest.raises(subprocess.CalledProcessError):
            record_dependencies(tmp_path, allowed)
