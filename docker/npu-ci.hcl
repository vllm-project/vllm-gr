# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

target "npu" {
  context = "."
  dockerfile = "docker/Dockerfile.npu.ci"
  platforms = ["linux/arm64"]
}
