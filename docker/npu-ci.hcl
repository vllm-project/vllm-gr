# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

variable "VLLM_GR_NPU_PIP_INDEX_URL" {
  default = ""
}

target "ascend-rc" {
  context = "https://github.com/vllm-project/vllm-ascend.git#v0.34.0rc1"
  dockerfile = "Dockerfile"
  platforms = ["linux/arm64"]
  args = {
    BUILDKIT_CONTEXT_KEEP_GIT_DIR = "1"
  }
}

target "npu" {
  context = "."
  dockerfile = "docker/Dockerfile.npu.ci"
  platforms = ["linux/arm64"]
  contexts = {
    ascend-rc-base = "target:ascend-rc"
  }
}

target "npu-release" {
  inherits = ["npu"]
  contexts = {
    ascend-rc-base = "docker-image://quay.io/ascend/vllm-ascend@sha256:d1e08b0bf3d85124c20a253adfa9d8ff10754367c432fd1e8cfb27bd8a8e070e"
  }
  args = {
    PIP_INDEX_URL = VLLM_GR_NPU_PIP_INDEX_URL != "" ? VLLM_GR_NPU_PIP_INDEX_URL : null
  }
}
