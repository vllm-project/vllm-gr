# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Identify native Qwen3 logits implementations without loading models at import time."""

from typing import Any


def uses_native_qwen3_logits(model: Any) -> bool:
    """Check whether the model uses Qwen3's native compute_logits."""
    compute_logits = getattr(getattr(model, "compute_logits", None), "__func__", None)
    if compute_logits is None:
        return False

    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    return compute_logits is Qwen3ForCausalLM.compute_logits


def uses_native_qwen3_moe_logits(model: Any) -> bool:
    """Check whether the model uses Qwen3Moe's native compute_logits."""
    compute_logits = getattr(getattr(model, "compute_logits", None), "__func__", None)
    if compute_logits is None:
        return False

    from vllm.model_executor.models.qwen3_moe import Qwen3MoeForCausalLM

    return compute_logits is Qwen3MoeForCausalLM.compute_logits
