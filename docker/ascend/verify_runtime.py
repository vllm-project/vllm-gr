# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Validate the independent NPU CI Python distribution without a device."""

import os
import subprocess
import sys
from importlib.metadata import distributions, entry_points, requires, version
from importlib.util import find_spec

import triton
from packaging.requirements import Requirement
from triton.backends import backends

expected = {
    "vllm": "0.34.0+empty",
    "torch": "2.10.0+cpu",
    "torch-npu": "2.10.0.post7",
    "triton": "3.6.0",
    "triton-ascend": "3.6.0.post2",
    "numpy": "2.2.6",
}
actual = {name: version(name) for name in expected}
assert actual == expected, actual
assert not any(
    dist.metadata["Name"].lower().replace("_", "-") == "vllm-ascend" for dist in distributions()
), "Legacy vLLM-Ascend installed"
gr_requirements = {
    requirement.name.lower().replace("_", "-"): str(requirement.specifier)
    for raw in requires("vllm-gr") or ()
    if (requirement := Requirement(raw)).marker is None
}
assert gr_requirements.get("vllm") == "==0.34.0"
assert gr_requirements.get("torch") == "==2.10.0"
assert gr_requirements.get("torch-npu") == "==2.10.0.post7"
assert "vllm-ascend" not in gr_requirements
modules = (
    "torch",
    "torch_npu",
    "triton",
    "pybind11",
    "elftools",
    "custom_ops_lib",
    "vllm_gr",
    "vllm_gr.platforms.npu",
)
missing = [name for name in modules if find_spec(name) is None]
assert not missing, missing
assert any(
    entry.name == "vllm_gr_ascend" and entry.value == "vllm_gr.platforms.npu:register"
    for entry in entry_points(group="vllm.platform_plugins")
)

# The CANN installation deliberately remains on the toolkit's own Python path
# for compiler/runtime use. Check the isolated inference distribution rather
# than treating optional CANN analytics packages as inference dependencies.
env = dict(os.environ)
env.pop("PYTHONPATH", None)
check = subprocess.run(
    [sys.executable, "-m", "pip", "check"],
    env=env,
    capture_output=True,
    text=True,
    check=False,
)
print(check.stdout, end="", flush=True)
if check.stderr:
    print(check.stderr, file=sys.stderr, end="")
if check.returncode:
    # Upstream Triton-Ascend 3.6.0.post2 pins NumPy 1.26.4; GR/VLLM's
    # NumPy/OpenCV requirements have no intersection with that declaration.
    # Keep the required GR ABI and reject every other dependency conflict.
    allowed = "triton-ascend 3.6.0.post2 has requirement numpy==1.26.4, but you have numpy 2.2.6."
    assert check.returncode == 1 and check.stdout.strip() == allowed, check.stdout
    print("Known Triton-Ascend NumPy metadata conflict; device qualification is required.")

assert triton.__version__ == expected["triton"], triton.__version__
assert "ascend" in backends, sorted(backends)
print("Native Ascend image validated:", actual, "Triton backends:", sorted(backends))
