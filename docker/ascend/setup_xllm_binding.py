# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Build xLLM's bindings without importing the driver-dependent TorchNPU module."""

from importlib.util import find_spec
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

spec = find_spec("torch_npu")
if spec is None or spec.origin is None:
    raise RuntimeError("TorchNPU must be installed before building xLLM bindings")
npu = Path(spec.origin).parent

setup(
    name="custom_ops",
    version="1.0",
    ext_modules=[
        CppExtension(
            name="custom_ops_lib",
            sources=["RegisterOps.cpp", "mega_kda_ops.cpp"],
            include_dirs=[
                str(npu / "include"),
                str(npu / "include/third_party/hccl/inc"),
                str(npu / "include/third_party/acl/inc"),
            ],
            library_dirs=[str(npu / "lib")],
            libraries=["torch_npu"],
        ),
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
