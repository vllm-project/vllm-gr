# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Build the local Torch dispatcher binding against the installed CANN toolkit."""

import os
from pathlib import Path

import torch_npu
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

if __name__ == "__main__":
    source = Path(__file__).resolve().parent
    cann = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    npu = Path(torch_npu.__file__).resolve().parent
    autogen = Path(os.environ["VLLM_GR_SEGMENT_ATTENTION_AUTOGEN"]).resolve()
    if not (autogen / "aclnn_vllm_gr_segment_aware_ragged_attention.h").is_file():
        raise RuntimeError("Build the CANN operator package before the Torch binding")
    setup(
        name="vllm_gr_segment_attention",
        packages=[],
        ext_modules=[
            CppExtension(
                "_vllm_gr_segment_attention",
                [str(source / "binding.cpp")],
                include_dirs=[str(npu / "include"), str(cann / "include"), str(autogen)],
                library_dirs=[str(npu / "lib"), str(cann / "lib64")],
                libraries=["torch_npu", "ascendcl", "nnopbase", "dl"],
                extra_compile_args=["-O2"],
            )
        ],
        cmdclass={"build_ext": BuildExtension.with_options(no_python_abi_suffix=True)},
    )
