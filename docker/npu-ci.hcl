# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

variable "VLLM_GR_NPU_PIP_INDEX_URL" {
  default = ""
}

target "npu" {
  context = "."
  dockerfile = "docker/Dockerfile.npu.ci"
  platforms = ["linux/arm64"]
  args = {
    PYPI_INDEX_URL = VLLM_GR_NPU_PIP_INDEX_URL != "" ? VLLM_GR_NPU_PIP_INDEX_URL : null
  }
}
