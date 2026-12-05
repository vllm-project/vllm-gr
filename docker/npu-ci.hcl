# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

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
