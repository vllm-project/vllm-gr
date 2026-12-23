# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import json
import subprocess
import sys

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_attention_failure_keeps_complete_json_report() -> None:
    # Exercise the subprocess report without importing the accelerator runtime.
    code = r"""
import os
from unittest.mock import MagicMock

from tools.mlu import probe_attention


def compare_errors(output_error, lse_error):
    output = MagicMock()
    output_delta = output.float.return_value.__sub__.return_value
    output_delta.abs.return_value.max.return_value.item.return_value = output_error
    lse = MagicMock()
    lse_delta = lse.__sub__.return_value
    lse_delta.abs.return_value.max.return_value.item.return_value = lse_error
    return probe_attention.compare(output, lse, None, None)


def collect_report(_args):
    os.write(1, b"native attention diagnostic\n")
    return {
        "prefill": compare_errors(float("nan"), 0.0),
        "decode": [compare_errors(0.0, float("inf"))],
    }


probe_attention.collect_report = collect_report
raise SystemExit(probe_attention.main())
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 1, result.stderr
    assert "native attention diagnostic" in result.stderr
    assert json.loads(result.stdout) == {
        "prefill": {"output_max_abs_error": "nan", "lse_max_abs_error": 0.0, "passed": False},
        "decode": [
            {"output_max_abs_error": 0.0, "lse_max_abs_error": "inf", "passed": False},
        ],
    }
