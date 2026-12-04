# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Regression coverage for the probe's process-level output contract."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import unittest
from pathlib import Path

PROBE = Path(__file__).with_name("probe_runtime.py")
HARNESS = """\
import ctypes
import os
import runpy
import sys

probe = runpy.run_path(sys.argv.pop(1))
should_fail = sys.argv.pop(1) == "fail"

def collect(args):
    print("python diagnostic", flush=True)
    os.write(1, b"native descriptor diagnostic\\n")
    # Leave stdout's C stdio buffer for libc to flush at process exit.
    ctypes.CDLL(None).printf(b"buffered C diagnostic")
    if should_fail:
        raise RuntimeError("collection failed")
    return {"schema_version": 1, "checks": {"probe": True}}

main = probe["main"]
main.__globals__["collect_report"] = collect
raise SystemExit(main())
"""


@unittest.skipUnless(os.name == "posix", "requires POSIX file descriptors and C stdio")
class ProbeOutputTest(unittest.TestCase):
    def test_native_diagnostics_use_stderr_on_success_and_failure(self) -> None:
        for mode in ("pass", "fail"):
            with self.subTest(mode=mode):
                result = subprocess.run(
                    [sys.executable, "-c", HARNESS, str(PROBE), mode],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                report = json.loads(result.stdout)
                succeeded = mode == "pass"
                self.assertEqual(result.returncode, 0 if succeeded else 1)
                self.assertEqual(report["checks"], {"probe": succeeded})
                if not succeeded:
                    self.assertEqual(report["probe_error"]["message"], "collection failed")
                self.assertIn("python diagnostic", result.stderr)
                self.assertIn("native descriptor diagnostic", result.stderr)
                self.assertIn("buffered C diagnostic", result.stderr)


class ProbeVersionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.check_versions = runpy.run_path(str(PROBE))["check_runtime_versions"]
        self.runtimes = {
            "torch": {
                "status": "imported",
                "distributions": {"torch": "2.14.0"},
                "module_version": "2.14.0+cpu",
            },
            "torch_mlu": {
                "status": "imported",
                "distributions": {"torch-mlu": "1.35.1+torch2.14.0", "byted-torch-mlu": None},
                "module_version": "1.35.1",
            },
            "vllm": {
                "status": "imported",
                "distributions": {"vllm": "0.33.0+mlu0.18.0.pt214"},
                "module_version": "0.33.0",
            },
            "vllm_mlu": {
                "status": "imported",
                "distributions": {"vllm-mlu": "0.18.0+vllm0.33.0.pt214"},
                "module_version": "0.18.0",
            },
        }

    def test_accepts_paired_vendor_builds(self) -> None:
        self.assertEqual(self.check_versions(self.runtimes), dict.fromkeys(self.runtimes, True))

    def test_rejects_previous_torch_release(self) -> None:
        self.runtimes["torch"]["module_version"] = "2.13.0"
        self.assertFalse(self.check_versions(self.runtimes)["torch"])

    def test_rejects_importable_runtimes_with_missing_or_different_build_metadata(self) -> None:
        cases = (
            ("torch_mlu", "torch-mlu", "1.35.1"),
            ("vllm", "vllm", "0.33.0"),
            ("vllm", "vllm", None),
            ("vllm_mlu", "vllm-mlu", "0.18.0+vllm0.33.0.pt213"),
        )
        for name, distribution, version in cases:
            with self.subTest(runtime=name, distribution_version=version):
                runtimes = {
                    **self.runtimes,
                    name: {
                        **self.runtimes[name],
                        "distributions": {distribution: version},
                    },
                }
                result = self.check_versions(runtimes)
                self.assertFalse(result.pop(name))
                self.assertTrue(all(result.values()))

    def test_rejects_an_exact_build_that_fails_to_import(self) -> None:
        self.runtimes["vllm_mlu"]["status"] = "error"
        self.assertFalse(self.check_versions(self.runtimes)["vllm_mlu"])


if __name__ == "__main__":
    unittest.main()
