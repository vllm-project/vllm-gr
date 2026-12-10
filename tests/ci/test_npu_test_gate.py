# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise the shell gate without selecting real accelerator devices."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import pytest

from tests.helpers.paths import REPO_ROOT

ROOT = REPO_ROOT


@unittest.skipUnless(shutil.which("bash"), "Bash is required for shell-gate controls")
class TestNPUGateRuntime(unittest.TestCase):
    def run_gate(
        self,
        *,
        npu: bool,
        runtime_status: int = 0,
        extra_args: list[str] | None = None,
        vendor_layouts: tuple[str, ...] = ("bin",),
    ) -> tuple[int, str, list[str]]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "trace"
            files = {
                "tools/run_test.sh": (ROOT / "tools/run_test.sh").read_text(),
                "tools/devices/resource.sh": (
                    f"npu_state={'true' if npu else 'false'}\n"
                    'get_gpu() { echo device >> "$GATE_TRACE"; echo 0; }\n'
                    # run_test.sh runs the visibility parser check on every path,
                    # so the stand-in must honor the same parsing contract.
                    "_cuda_device_indices() {\n"
                    # One event per gate run: the first call is the parser check.
                    '    [ -e "$GATE_TRACE.indices" ] || {\n'
                    '        echo indices >> "$GATE_TRACE"\n'
                    '        : > "$GATE_TRACE.indices"\n'
                    "    }\n"
                    "    local n=$1\n"
                    '    if [ -z "${CUDA_VISIBLE_DEVICES+x}" ]; then\n'
                    "        seq 0 $((n - 1))\n"
                    "        return 0\n"
                    "    fi\n"
                    '    [ -n "$CUDA_VISIBLE_DEVICES" ] || return 1\n'
                    "    case $CUDA_VISIBLE_DEVICES in *[!0-9,]*) return 1 ;; esac\n"
                    "    local IFS=',' i\n"
                    "    for i in $CUDA_VISIBLE_DEVICES; do\n"
                    '        [ "$i" -lt "$n" ] && echo "$i"\n'
                    "    done\n"
                    "    return 0\n"
                    "}\n"
                    'python3() { echo "runtime:$*" >> "$GATE_TRACE"; '
                    'return "$RUNTIME_STATUS"; }\n'
                    'pre-commit() { echo cuda-tests >> "$GATE_TRACE"; }\n'
                ),
                "tests/development/test_resource.sh": (
                    '#!/bin/bash\necho resources >> "$GATE_TRACE"\n'
                ),
                "tools/pre_commit/run_tests.sh": (
                    '#!/bin/bash\necho "pytest:$VLLM_GR_TARGET_DEVICE" >> "$GATE_TRACE"\n'
                ),
                "tools/ci/run_native_npu_tests.sh": (
                    "#!/bin/bash\n"
                    '[[ "$VLLM_GR_TARGET_DEVICE" == npu && '
                    '"$VLLM_PLUGINS" == vllm_gr,vllm_gr_ascend ]] || exit 1\n'
                    'echo "native:$1:${ASCEND_RT_VISIBLE_DEVICES:-}" >> "$GATE_TRACE"\n'
                    'if [[ "$RUNTIME_STATUS" != 0 ]]; then\n'
                    '    echo "matching native environment required" >&2\n'
                    '    exit "$RUNTIME_STATUS"\n'
                    "fi\n"
                ),
                "tools/packaging/run_wheel_smoke_test.sh": (
                    "#!/bin/bash\n"
                    'if [[ "$VLLM_GR_TARGET_DEVICE" == npu ]]; then\n'
                    '    device="$ASCEND_RT_VISIBLE_DEVICES"\n'
                    "else\n"
                    '    device="$CUDA_VISIBLE_DEVICES"\n'
                    "fi\n"
                    'echo "wheel:$VLLM_GR_TARGET_DEVICE:$device:$*" >> "$GATE_TRACE"\n'
                ),
            }
            vendor_root = "toolkit/opp/vendors/custom_xllm_math"
            for layout in vendor_layouts:
                files[f"{vendor_root}/{layout}/set_env.bash"] = (
                    '[[ "$LD_LIBRARY_PATH" == "$ASCEND_TOOLKIT_HOME/opp/vendors/'
                    'custom_xllm_math/op_api/lib" ]] || exit 1\n'
                    f'echo "vendor:{layout}" >> "$GATE_TRACE"\n'
                )
            for name, contents in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents, encoding="utf-8", newline="\n")
                path.chmod(0o755)
            env = os.environ.copy()
            env.pop("CONDA_PREFIX", None)
            env.pop("VLLM_GR_TARGET_DEVICE", None)
            env.pop("VLLM_PLUGINS", None)
            env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
            env.pop("LD_LIBRARY_PATH", None)
            env.pop("ASCEND_HOME_PATH", None)
            env.update(
                GATE_TRACE=trace.as_posix(),
                RUNTIME_STATUS=str(runtime_status),
                ASCEND_TOOLKIT_HOME=(root / "toolkit").as_posix(),
            )
            result = subprocess.run(
                ["bash", "tools/run_test.sh", *(extra_args or [])],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
            events = trace.read_text().splitlines() if trace.exists() else []
            return result.returncode, result.stderr, events

    def test_wrong_npu_runtime_stops_before_resources_and_pytest(self) -> None:
        code, error, events = self.run_gate(npu=True, runtime_status=1)
        self.assertNotEqual(code, 0)
        self.assertIn("matching native environment", error)
        self.assertEqual(events, ["native:ready:"])

    def test_matching_npu_runtime_reaches_tests_with_explicit_target(self) -> None:
        code, error, events = self.run_gate(npu=True)
        self.assertEqual(code, 0, error)
        self.assertEqual(events, ["native:ready:"])

    @pytest.mark.l1  # type: ignore[misc]
    def test_vendor_env_layout_selection(self) -> None:
        for layouts, _expected in (
            (("new layout",), "vendor:new layout"),
            (("bin", "legacy"), "vendor:bin"),
            (("one", "two"), None),
            ((), None),
        ):
            with self.subTest(layouts=layouts):
                code, error, events = self.run_gate(
                    npu=True, vendor_layouts=layouts, extra_args=["--device-id", "3"]
                )
                # A legacy vendor layout must no longer affect the active gate.
                self.assertEqual(code, 0, error)
                self.assertEqual(events, ["native:ready:3"])

    def test_cuda_gate_does_not_require_an_ascend_runtime(self) -> None:
        code, error, events = self.run_gate(npu=False, runtime_status=1)
        self.assertEqual(code, 0, error)
        self.assertEqual(events, ["indices", "resources", "device", "cuda-tests"])

    def test_explicit_device_still_runs_the_parser_check(self) -> None:
        code, error, events = self.run_gate(npu=False, extra_args=["--device-id", "3"])
        self.assertEqual(code, 0, error)
        # The parser check runs, auto-detection does not.
        self.assertEqual(events, ["indices", "cuda-tests"])

    @pytest.mark.l1  # type: ignore[misc]
    def test_wheel_smoke_runs_after_tests_on_selected_device(self) -> None:
        for npu, target, gate in ((True, "npu", "pytest:npu"), (False, "cuda", "cuda-tests")):
            with self.subTest(target=target):
                code, error, events = self.run_gate(
                    npu=npu, extra_args=["--device-id", "3", "--wheel"]
                )
                self.assertEqual(code, 0, error)
                if npu:
                    self.assertEqual(events, ["native:merge:3"])
                else:
                    self.assertEqual(events[-2:], [gate, f"wheel:{target}:3:--python python3"])

    def test_empty_device_id_is_rejected(self) -> None:
        for args in (["--device-id="], ["--device-id", ""]):
            code, error, events = self.run_gate(npu=False, extra_args=args)
            self.assertNotEqual(code, 0)
            self.assertIn("requires a non-empty value", error)


if __name__ == "__main__":
    unittest.main()


pytestmark = pytest.mark.cpu_test
