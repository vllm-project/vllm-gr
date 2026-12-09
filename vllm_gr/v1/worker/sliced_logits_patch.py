# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Runtime installer for sliced-vocabulary logits projection."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch
from vllm.logger import init_logger

from vllm_gr.ops.sliced_logits import (
    compute_sliced_logits,
    get_vocab_slice,
)

logger = init_logger(__name__)

_SLICED_LOGITS_PATCHED = False
_GR_VOCAB_SLICE_ACTIVE = ContextVar("gr_vocab_slice_active", default=False)


@contextmanager
def gr_vocab_slice() -> Iterator[None]:
    """Apply a configured CUDA vocabulary window during GR projection only."""
    token = _GR_VOCAB_SLICE_ACTIVE.set(True)
    try:
        yield
    finally:
        _GR_VOCAB_SLICE_ACTIVE.reset(token)


def _make_clamped_v2_topk(original):
    # Late importers may already bind the patched defining-module function.
    # Reuse it rather than stacking another wrapper for every import site.
    if getattr(original, "_vllm_gr_clamped_topk", False):
        return original

    @wraps(original)
    def compute_topk_scores(logits, num_logprobs, *args, **kwargs):
        if logits is not None and torch.is_tensor(logits) and logits.numel() > 0:
            num_logprobs = min(num_logprobs, logits.size(-1))
        return original(logits, num_logprobs, *args, **kwargs)

    setattr(compute_topk_scores, "_vllm_gr_clamped_topk", True)
    return compute_topk_scores


def apply_sliced_logits_patch() -> bool:
    """Install sliced-logits hooks and report whether this call applied them."""
    global _SLICED_LOGITS_PATCHED

    if _SLICED_LOGITS_PATCHED:
        return False

    try:
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        original_get_logits = LogitsProcessor._get_logits

        def patched_get_logits(self, hidden_states, lm_head, embedding_bias, skip_gather=False):
            window = get_vocab_slice(self)
            if not _GR_VOCAB_SLICE_ACTIVE.get() or window is None:
                return original_get_logits(
                    self, hidden_states, lm_head, embedding_bias, skip_gather
                )
            return compute_sliced_logits(
                hidden_states,
                lm_head,
                embedding_bias,
                offset=window[0],
                slice_size=window[1],
                logits_processor=self,
                orig_get_logits=original_get_logits,
                skip_gather=skip_gather,
            )

        LogitsProcessor._get_logits = patched_get_logits

        # A narrow vocabulary slice can have fewer logits than requested
        # logprobs. Patch the defining function and its bound V2 aliases.
        try:
            from vllm.v1.worker.gpu.sample import logprob as v2_logprob

            v2_logprob.compute_topk_scores = _make_clamped_v2_topk(v2_logprob.compute_topk_scores)
        except Exception as exc:
            logger.debug("vllm_gr: Could not patch V2 compute_topk_scores: %s", exc)

        for _v2_module_name in (
            "vllm.v1.worker.gpu.sample.sampler",
            "vllm.v1.worker.gpu.spec_decode.rejection_sampler",
        ):
            try:
                import importlib

                _v2_module = importlib.import_module(_v2_module_name)
                _bound = getattr(_v2_module, "compute_topk_scores", None)
                if callable(_bound):
                    setattr(_v2_module, "compute_topk_scores", _make_clamped_v2_topk(_bound))
            except Exception as exc:
                logger.debug(
                    "vllm_gr: Could not patch %s.compute_topk_scores: %s",
                    _v2_module_name,
                    exc,
                )

        _SLICED_LOGITS_PATCHED = True
        logger.info("vllm_gr: Patched LogitsProcessor._get_logits for sliced vocabulary projection")
        return True
    except Exception as exc:
        logger.debug("vllm_gr: Skipping sliced-logits patch: %s", exc)
        return False
