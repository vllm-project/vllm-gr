# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Build the xLLM binding against the active TorchNPU headers and library."""

from importlib.util import find_spec
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

spec = find_spec("torch_npu")
if spec is None or spec.origin is None:
    raise RuntimeError("The xLLM binding needs the vendor TorchNPU package")
npu = Path(spec.origin).parent
sources = ["RegisterOps.cpp"]
if Path("mega_kda_ops.cpp").is_file():
    sources.append("mega_kda_ops.cpp")

setup(
    name="custom_ops",
    version="1.0",
    ext_modules=[
        CppExtension(
            "custom_ops_lib",
            sources,
            include_dirs=[
                str(npu / "include"),
                str(npu / "include/third_party/hccl/inc"),
                str(npu / "include/third_party/acl/inc"),
            ],
            library_dirs=[str(npu / "lib")],
            libraries=["torch_npu"],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
