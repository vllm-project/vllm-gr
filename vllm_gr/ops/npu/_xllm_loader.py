# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compatibility entry for the legacy Ascend integration until its removal."""

from vllm_gr.platforms.npu.backend.ops.xllm.loader import (
    custom_ops,
    has_op,
    load_xllm_ops,
)

__all__ = ["custom_ops", "has_op", "load_xllm_ops"]
