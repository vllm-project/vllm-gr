# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Eligibility for decoding a prompt independently of its generated suffix."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel
    from transformers import PreTrainedTokenizerFast


@cache
def _decoder_types() -> tuple[type[Tokenizer], type[ByteLevel], type[PreTrainedTokenizerFast]]:
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel
    from transformers import PreTrainedTokenizerFast

    return Tokenizer, ByteLevel, PreTrainedTokenizerFast


@cache
def _pool_mixin() -> type | None:
    from vllm.tokenizers import hf

    return getattr(hf, "ThreadSafeHFTokenizerMixin", None)


def get_bytelevel_decoder(tokenizer: Any) -> Tokenizer | None:
    """Cache only imported types. Recheck mutable state on each lazy read."""
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or getattr(tokenizer, "clean_up_tokenization_spaces", False):
        return None

    native, bytelevel, hf_fast = _decoder_types()
    if type(backend) is not native or type(backend.decoder) is not bytelevel:
        return None
    if not isinstance(tokenizer, hf_fast):
        return None

    # vLLM's tokenizer pool forwards public calls to copies of its first base.
    cls = type(tokenizer)
    if cls.__module__ == "vllm.tokenizers.hf" and _pool_mixin() in cls.__bases__:
        cls = cls.__bases__[0]
    overrides = vars(tokenizer)
    if (
        "decode" in overrides
        or "_decode" in overrides
        or cls.decode is not hf_fast.decode
        or cls._decode is not hf_fast._decode
    ):
        return None
    return backend
