# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Fast detokenization helpers that bypass the HuggingFace Python wrapper.

``transformers`` ``batch_decode`` / batched ``decode`` first recursively
converts every token id through the pure-Python ``to_py_obj`` helper and then
loops over sequences in Python, calling the single-sequence Rust ``decode``
once per beam.  The underlying ``tokenizers.Tokenizer`` (``tokenizer._tokenizer``)
already exposes a natively batched ``decode_batch`` (and a single ``decode``)
implemented in Rust.  Routing straight to those methods removes the
``to_py_obj`` traversal and the per-sequence Python call frames.

Both ``decode`` and ``decode_batch`` on the Rust tokenizer are ``&self``
(PyO3) methods, so they are safe to call concurrently without the
``TokenizerPool`` deep-copy borrow.

Correctness guard (behavior probe): merely having a ``_tokenizer`` backend is
not proof that bypassing the HuggingFace wrapper is byte-safe.  Since
transformers v5 even legacy tokenizers (e.g. ``Qwen2Tokenizer``) subclass the
tokenizers backend and report ``is_fast=True``, an ``isinstance`` check cannot
distinguish them.  Such a legacy tokenizer's wrapper can also retain added-token
markers that the raw Rust backend skips by default.  Both the probe and the
selected backend call must pass the same explicit ``skip_special_tokens`` flag:
comparing a default call with an explicit ``False`` rejects a compatible
backend, while using the default on the fast path can drop ChatML markers from
the prompt prefix and silently corrupt downstream text slicing (evaluators
slice ``text[len(prompt):]``).  Wrapper-specific added-token behavior can still
differ under matching flags.  ``_rust_decode_verified`` therefore probes every
*special* added token (alone, next to a regular id, and adjacent to every
special id), plus a small sample of regular added tokens and their adjacent
pairs, once per tokenizer and enables the Rust path only when both decoders
agree.  Custom ``_decode`` implementations and probes that would exceed a fixed
decode-call budget conservatively disable the raw path.  ``skip_special_tokens``
defaults to ``False``, matching the no-kwarg call sites (and transformers v5's
default), so ChatML markers in the prompt prefix are preserved and the prefix
round-trips exactly.
"""

from __future__ import annotations

import weakref
from collections.abc import Sequence

__all__ = [
    "fast_batch_decode",
    "fast_decode",
]

# tokenizer -> bool: whether its raw Rust backend decodes added tokens
# identically to the HuggingFace wrapper.
_RUST_DECODE_VERIFIED: weakref.WeakKeyDictionary[object, bool] = weakref.WeakKeyDictionary()

# Cap the one-time verification probe so tokenizers with many added tokens do
# not spend seconds in an O(n^2) pair sweep on the first decode call.
_PROBE_DECODE_CALL_BUDGET = 8192
_REGULAR_PROBE_SAMPLE = 32


def _rust_backend(tokenizer):
    """Return the native ``tokenizers.Tokenizer`` if available, else None."""
    return getattr(tokenizer, "_tokenizer", None)


def _has_standard_decode(tokenizer) -> bool:
    """True iff ``tokenizer`` uses transformers' stock ``_decode`` method."""
    try:
        from transformers import PreTrainedTokenizerFast
    except ImportError:
        return False
    standard = getattr(PreTrainedTokenizerFast, "_decode", None)
    if standard is None or getattr(type(tokenizer), "_decode", None) is not standard:
        return False
    # Instance-level overrides shadow the class method without changing its type.
    return "_decode" not in getattr(tokenizer, "__dict__", {})


def _rust_decode_verified(tokenizer, backend) -> bool:
    """True iff the raw Rust backend decodes added tokens like the HF wrapper.

    Probed once per tokenizer instance (cached weakly).  Every *special*
    added token is compared alone, next to a regular token, and in every
    adjacent special-token pair, plus a small sample of regular added tokens
    and every ordered pair among that sample, under both
    ``skip_special_tokens`` values.  Wrapper cleanup can change multi-token
    sequences, so it must be disabled before using the raw backend.  Custom
    ``_decode`` implementations and probes that would exceed
    ``_PROBE_DECODE_CALL_BUDGET`` conservatively disable the raw path.
    """
    # Check before the cached probe: this setting can change at runtime.
    if getattr(tokenizer, "clean_up_tokenization_spaces", False):
        return False

    try:
        cached = _RUST_DECODE_VERIFIED.get(tokenizer)
    except TypeError:
        cached = None  # non-weakrefable tokenizer: do not cache, probe per call
    if cached is not None:
        return cached

    ok = False
    decoder = getattr(tokenizer, "added_tokens_decoder", None)
    if decoder and _has_standard_decode(tokenizer):
        special_ids: list[int] = []
        regular_ids: list[int] = []
        for token_id, added_token in decoder.items():
            if getattr(added_token, "special", False):
                special_ids.append(token_id)
            else:
                regular_ids.append(token_id)
        regular_sample = regular_ids[:_REGULAR_PROBE_SAMPLE]
        remaining = _PROBE_DECODE_CALL_BUDGET

        def check(ids: list[int]) -> bool:
            nonlocal remaining
            for skip_special_tokens in (False, True):
                if remaining <= 0:
                    return False
                remaining -= 1
                if backend.decode(ids, skip_special_tokens=skip_special_tokens) != tokenizer.decode(
                    ids, skip_special_tokens=skip_special_tokens
                ):
                    return False
            return True

        ok = True
        singleton_sequences = [[token_id] for token_id in special_ids + regular_sample]
        if 2 * len(singleton_sequences) > remaining:
            ok = False
        else:
            for ids in singleton_sequences:
                if not check(ids):
                    ok = False
                    break

        if ok and special_ids:
            neighbor = regular_ids[0] if regular_ids else None
            if neighbor is None:
                try:
                    vocab = tokenizer.get_vocab()
                except (AttributeError, TypeError):
                    vocab = None
                if isinstance(vocab, dict):
                    special_set = set(special_ids) | set(
                        getattr(tokenizer, "all_special_ids", ()) or ()
                    )
                    neighbor = next(
                        (token_id for token_id in vocab.values() if token_id not in special_set),
                        None,
                    )
            neighbor_count = 2 * len(special_ids) if neighbor is not None else 0
            if 2 * neighbor_count > remaining:
                ok = False
            elif neighbor is not None:
                for token_id in special_ids:
                    if not check([neighbor, token_id]) or not check([token_id, neighbor]):
                        ok = False
                        break

        if ok and special_ids:
            if 2 * len(special_ids) ** 2 > remaining:
                ok = False
            else:
                for left in special_ids:
                    for right in special_ids:
                        if not check([left, right]):
                            ok = False
                            break
                    if not ok:
                        break

        if ok and regular_sample:
            if 2 * len(regular_sample) ** 2 > remaining:
                ok = False
            else:
                for left in regular_sample:
                    for right in regular_sample:
                        if not check([left, right]):
                            ok = False
                            break
                    if not ok:
                        break

    try:
        _RUST_DECODE_VERIFIED[tokenizer] = ok
    except TypeError:
        pass
    return ok


def _fast_tokenizer(tokenizer):
    """True iff ``tokenizer`` is a HuggingFace *fast* tokenizer (or a
    thread-safe pool wrapper around one, as produced by vLLM's
    ``maybe_make_thread_pool`` via in-place ``__class__`` reassignment).

    Only fast tokenizers carry the ``_decode`` fast path used by the
    fallbacks below; slow tokenizers define ``_decode`` as an abstract
    ``NotImplementedError`` stub, so they must keep going through
    ``decode`` / ``batch_decode``.
    """
    return bool(getattr(tokenizer, "is_fast", False))


def fast_decode(tokenizer, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
    """Decode a single sequence, preferring the native Rust ``Tokenizer.decode``.

    ``skip_special_tokens`` defaults to ``False`` to match the no-kwarg call
    sites (and transformers v5's default).  The Rust path is used only after a
    behavior probe proves it matches the wrapper; otherwise this delegates to
    ``tokenizer.decode``.  The keyword is forwarded only when ``True`` on the
    fallback so minimal tokenizer stubs implementing just ``decode(ids)``
    keep working.
    """
    ids = list(token_ids)
    backend = _rust_backend(tokenizer)
    if (
        backend is not None
        and hasattr(backend, "decode")
        and _rust_decode_verified(tokenizer, backend)
    ):
        if skip_special_tokens:
            return backend.decode(ids, skip_special_tokens=True)
        return backend.decode(ids, skip_special_tokens=False)
    # Fast-tokenizer shortcut: ``PreTrainedTokenizerFast._decode`` is the
    # terminal implementation that ``decode`` dispatches to after its
    # ``to_py_obj`` conversion.  The inputs here are already plain Python
    # lists, so calling ``_decode`` directly skips the per-element recursive
    # ``to_py_obj`` traversal (measured ~2x on 128-beam batches) while
    # producing byte-identical output (same Rust decode + same
    # ``clean_up_tokenization_spaces`` default: ``_decode`` is invoked with
    # its ``clean_up_tokenization_spaces`` default of ``None``, matching the
    # single-sequence branch of ``decode``).
    if _fast_tokenizer(tokenizer):
        _decode = getattr(tokenizer, "_decode", None)
        if callable(_decode):
            return _decode(ids, skip_special_tokens=skip_special_tokens)
    if skip_special_tokens:
        return tokenizer.decode(ids, skip_special_tokens=True)
    return tokenizer.decode(ids)


def fast_batch_decode(
    tokenizer,
    sequences: Sequence[Sequence[int]],
    skip_special_tokens: bool = False,
) -> list[str]:
    """Decode a batch of sequences, preferring the native Rust ``decode_batch``.

    ``skip_special_tokens`` defaults to ``False`` to match the no-kwarg call
    sites (and transformers v5's default).  The Rust path is used only after a
    behavior probe proves it matches the wrapper; otherwise this falls back to
    ``tokenizer.batch_decode`` and then to a per-sequence ``decode`` loop.
    The keyword is only forwarded when ``True`` to stay compatible with
    minimal tokenizer stubs.
    """
    seqs = [list(seq) for seq in sequences]
    backend = _rust_backend(tokenizer)
    if (
        backend is not None
        and hasattr(backend, "decode_batch")
        and _rust_decode_verified(tokenizer, backend)
    ):
        if skip_special_tokens:
            return backend.decode_batch(seqs, skip_special_tokens=True)
        return backend.decode_batch(seqs, skip_special_tokens=False)
    # Fast-tokenizer shortcut: ``batch_decode`` forwards to ``decode``'s
    # batched branch, which runs the recursive ``to_py_obj`` conversion over
    # the already-plain-``int`` sequences and then loops ``_decode`` per
    # sequence, forwarding ``clean_up_tokenization_spaces=None`` (its own
    # default).  Calling ``_decode`` directly over the same loop skips the
    # traversal and the nested dispatch (measured ~2x on 128-beam batches)
    # while staying byte-identical: omitting the cleanup kwarg leaves it at
    # ``None`` in ``_decode``'s signature, which resolves from
    # ``self.clean_up_tokenization_spaces`` — hard-coding ``False`` would
    # silently skip cleanup for tokenizers explicitly configured with
    # ``clean_up_tokenization_spaces=True``.
    if _fast_tokenizer(tokenizer):
        _decode = getattr(tokenizer, "_decode", None)
        if callable(_decode):
            return [_decode(seq, skip_special_tokens=skip_special_tokens) for seq in seqs]
    if hasattr(tokenizer, "batch_decode"):
        if skip_special_tokens:
            return tokenizer.batch_decode(seqs, skip_special_tokens=True)
        return tokenizer.batch_decode(seqs)
    if skip_special_tokens:
        return [tokenizer.decode(seq, skip_special_tokens=True) for seq in seqs]
    return [tokenizer.decode(seq) for seq in seqs]
