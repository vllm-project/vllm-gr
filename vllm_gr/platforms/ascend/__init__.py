# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Integration with the external vllm-ascend platform provider.

Worker adapters live in vllm_gr.v1.worker.npu.v2. The independent native
backend lives in vllm_gr.platforms.npu.
"""

from typing import Final

ASCEND_KV_BLOCK_SIZE: Final = 128
