# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Decode Beam outputs using the native single-sequence decoder when safe.

Short beams share one decoder lookup per request. Calling Rust ``decode``
directly avoids both the Hugging Face wrapper and Rayon batch scheduling.
Pass the skip flag explicitly because Rust defaults to dropping special tokens.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Literal

__all__ = [
    "get_native_decode",
    "fast_batch_decode",
    "fast_decode",
]


_DECODE_METHODS = ("decode", "batch_decode", "_decode")


def get_native_decode(tokenizer):
    """Return the native decoder only while all public decode semantics match."""
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or getattr(tokenizer, "clean_up_tokenization_spaces", False):
        return None

    import tokenizers
    from transformers import PreTrainedTokenizerFast

    if type(backend) is not tokenizers.Tokenizer or not isinstance(
        tokenizer, PreTrainedTokenizerFast
    ):
        return None
    if not vars(tokenizer).keys().isdisjoint(_DECODE_METHODS):
        return None

    cls = _decoder_class(type(tokenizer))
    if any(
        getattr(cls, name) is not getattr(PreTrainedTokenizerFast, name) for name in _DECODE_METHODS
    ):
        return None
    return backend.decode


def _decoder_class(cls: type) -> type:
    """vLLM's pool forwards calls to copies of its first base."""
    if cls.__module__ == "vllm.tokenizers.hf":
        import vllm.tokenizers.hf as hf

        if getattr(hf, "ThreadSafeHFTokenizerMixin", None) in cls.__bases__:
            return cls.__bases__[0]
    return cls


def _decode_options(tokenizer, name: str) -> set[str] | None:
    """Inspect the wrapped decoder once, but invoke it through the pool."""
    cls = _decoder_class(type(tokenizer))
    owner = cls if cls is not type(tokenizer) and name not in vars(tokenizer) else tokenizer
    method = getattr(owner, name, None)
    if not callable(method):
        return None
    if name == "batch_decode":
        from transformers import PreTrainedTokenizerBase

        # Inherited HF batching can pass nested IDs or inject cleanup=None.
        if getattr(method, "__func__", method) is PreTrainedTokenizerBase.batch_decode:
            return None

    options = {"skip_special_tokens", "clean_up_tokenization_spaces"}
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        # Opaque extension methods must honor the requested options.
        return options
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return options
    return {
        p.name
        for p in params.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and p.name in options
    }


def _decode_kwargs(options: set[str], skip: bool, cleanup: bool | None = None) -> dict[str, bool]:
    kwargs = {}
    if skip or "skip_special_tokens" in options:
        kwargs["skip_special_tokens"] = skip
    if cleanup is not None:
        kwargs["clean_up_tokenization_spaces"] = cleanup
    return kwargs


def fast_decode(tokenizer, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
    """Decode a single sequence, preferring the native Rust ``Tokenizer.decode``.

    ``skip_special_tokens`` defaults to ``False`` to match the no-kwarg call
    sites (and transformers v5's default).  Custom decoders go through
    ``tokenizer.decode``. Pass the flag explicitly even when False unless
    the fallback only implements ``decode(ids)``.
    """
    ids = list(token_ids)
    decode = get_native_decode(tokenizer)
    if decode is not None:
        return decode(ids, skip_special_tokens=skip_special_tokens)
    options = _decode_options(tokenizer, "decode") or set()
    kwargs = _decode_kwargs(options, skip_special_tokens)
    return tokenizer.decode(ids, **kwargs)


def fast_batch_decode(
    tokenizer,
    sequences: Sequence[Sequence[int]],
    skip_special_tokens: bool = False,
    *,
    clean_up_tokenization_spaces: bool | None = None,
    fallback: Literal["decode", "batch_decode"] = "batch_decode",
) -> list[str]:
    """Decode one request's beams in order, resolving the native decoder once.

    Callers that used per-row decoding set ``fallback="decode"`` to preserve
    custom single-sequence formatting. Omitted cleanup stays omitted.
    """
    decode = None if clean_up_tokenization_spaces else get_native_decode(tokenizer)
    if decode is not None:
        return [decode(ids, skip_special_tokens=skip_special_tokens) for ids in sequences]

    single = _decode_options(tokenizer, "decode") or set()
    kwargs = _decode_kwargs(single, skip_special_tokens, clean_up_tokenization_spaces)
    if fallback == "batch_decode":
        batch = _decode_options(tokenizer, "batch_decode")
        if batch is not None and kwargs.keys() <= batch:
            options = _decode_kwargs(batch, skip_special_tokens, clean_up_tokenization_spaces)
            return tokenizer.batch_decode([list(seq) for seq in sequences], **options)

    # HTTP reuses mutable IDs for its response. Keep immutable tuples as cache keys.
    return [
        tokenizer.decode(seq.copy() if isinstance(seq, list) else seq, **kwargs)
        for seq in sequences
    ]
