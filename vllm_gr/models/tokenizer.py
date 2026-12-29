# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Eligibility for decoding a prompt independently of its generated suffix."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tokenizers import Tokenizer


def get_bytelevel_decoder(tokenizer: Any) -> Tokenizer | None:
    """Return the native backend only for unmodified HF ByteLevel decoding."""
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or getattr(tokenizer, "clean_up_tokenization_spaces", False):
        return None

    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel
    from transformers import PreTrainedTokenizerFast

    if type(backend) is not Tokenizer or type(backend.decoder) is not ByteLevel:
        return None
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        return None

    # vLLM's tokenizer pool forwards public calls to copies of its first base.
    cls = type(tokenizer)
    if cls.__module__ == "vllm.tokenizers.hf":
        from vllm.tokenizers import hf

        if getattr(hf, "ThreadSafeHFTokenizerMixin", None) in cls.__bases__:
            cls = cls.__bases__[0]
    for name in ("decode", "_decode"):
        if name in vars(tokenizer) or getattr(cls, name) is not getattr(
            PreTrainedTokenizerFast, name
        ):
            return None
    return backend
