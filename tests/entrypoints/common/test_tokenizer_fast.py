# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Parity tests for ``vllm_gr.entrypoints.common.detokenization``.

Check native dispatch, public decoder overrides and cleanup parity.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, call

import pytest

from vllm_gr.entrypoints.common.detokenization import (
    fast_batch_decode,
    fast_decode,
    get_native_decode,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast

pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

# WordLevel vocab whose multi-token decode exposes wrapper cleanup:
# without cleanup "hello ,", with cleanup "hello,".
VOCAB = {"hello": 0, ",": 1, "extra": 2, "world": 3}


def _make_tokenizer(clean_up_tokenization_spaces: bool) -> PreTrainedTokenizerFast:
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(VOCAB)),
        clean_up_tokenization_spaces=clean_up_tokenization_spaces,
    )
    tokenizer.add_tokens(["extra"])
    return tokenizer


SID_MARKERS = ["<|sid_begin|>", "<s_a_1>", "<s_b_2>", "<s_c_3>", "<|sid_end|>"]
SEQUENCES = [[0, 1], [0, 1, 2], [0, 0], [3, 1, 0, 2], [0]]


def test_native_single_resolved_once_per_request(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.tokenizers.hf import maybe_make_thread_pool

    from vllm_gr.entrypoints.common import detokenization

    tokenizer = maybe_make_thread_pool(_make_tokenizer(False))
    assert get_native_decode(tokenizer) == tokenizer._tokenizer.decode
    rows = [(0, 1), [3], (0, 1)]
    expected = [tokenizer.decode(row, skip_special_tokens=False) for row in rows]
    decode = Mock(wraps=tokenizer._tokenizer.decode)
    resolve = Mock(return_value=decode)
    monkeypatch.setattr(detokenization, "get_native_decode", resolve)
    assert fast_batch_decode(tokenizer, rows, fallback="decode") == expected
    resolve.assert_called_once_with(tokenizer)
    assert decode.call_args_list == [call(row, skip_special_tokens=False) for row in rows]


def test_special_markers_and_explicit_cleanup() -> None:
    tokenizer = _make_tokenizer(False)
    tokenizer.add_tokens(["<sid>"], special_tokens=True)
    marker = tokenizer.convert_tokens_to_ids("<sid>")
    ids = [marker, 0, 1]
    assert get_native_decode(tokenizer) is not None
    for skip in (False, True):
        expected = tokenizer.decode(ids, skip_special_tokens=skip)
        assert fast_decode(tokenizer, ids, skip) == expected
        assert fast_batch_decode(tokenizer, [ids], skip) == [expected]
    for cleanup in (True, False):
        tokenizer.clean_up_tokenization_spaces = not cleanup
        assert fast_batch_decode(tokenizer, [ids], clean_up_tokenization_spaces=cleanup) == [
            tokenizer.decode(ids, clean_up_tokenization_spaces=cleanup)
        ]


def test_fallback_overrides_tokenizer_skip_default() -> None:
    def decode(ids: list[int], *, skip_special_tokens: bool = True) -> str:
        return "item" if skip_special_tokens else "<sid>item</sid>"

    def batch_decode(rows: list[list[int]], *, skip_special_tokens: bool = True) -> list[str]:
        return [decode(row, skip_special_tokens=skip_special_tokens) for row in rows]

    single = SimpleNamespace(decode=decode)
    both = SimpleNamespace(decode=decode, batch_decode=batch_decode)
    batch = SimpleNamespace(decode=lambda ids: "single", batch_decode=batch_decode)
    for skip, expected in ((False, "<sid>item</sid>"), (True, "item")):
        assert fast_decode(single, [1], skip) == expected
        assert fast_batch_decode(single, [[1]], skip) == [expected]
        assert fast_batch_decode(both, [[1]], skip) == [expected]
        assert fast_batch_decode(batch, [[1]], skip) == [expected]
    assert fast_batch_decode(batch, [[1]], fallback="decode") == ["single"]


def test_fallback_does_not_drop_skip_to_satisfy_cleanup() -> None:
    class SplitOptions:
        def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
            return "item" if skip_special_tokens else "<sid>item</sid>"

        def batch_decode(
            self, rows: list[list[int]], *, clean_up_tokenization_spaces: bool
        ) -> list[str]:
            return [self.decode(row) for row in rows]

    # Neither API supports both options. Do not silently strip markers.
    with pytest.raises(TypeError, match="clean_up_tokenization_spaces"):
        fast_batch_decode(SplitOptions(), [[1]], clean_up_tokenization_spaces=False)


def test_fallback_keeps_ids_only_decoder_and_propagates_errors() -> None:
    class Minimal:
        def decode(self, ids: list[int]) -> str:
            return str(ids[0])

    class Broken:
        def decode(self, ids: list[int], **kwargs: bool) -> str:
            if kwargs:
                raise TypeError("decoder failed")
            return "unexpected retry"

    assert fast_decode(Minimal(), [1]) == "1"
    assert fast_batch_decode(Minimal(), [[1], [2]]) == ["1", "2"]
    with pytest.raises(TypeError, match="decoder failed"):
        fast_batch_decode(Broken(), [[1]])


def test_cleanup_changes_preserve_decode_parity() -> None:
    tokenizer = _make_tokenizer(False)
    for cleanup in (False, True, False):
        tokenizer.clean_up_tokenization_spaces = cleanup
        assert (get_native_decode(tokenizer) is None) == cleanup
        for skip in (False, True):
            expected = [tokenizer.decode(row, skip_special_tokens=skip) for row in SEQUENCES]
            assert [fast_decode(tokenizer, row, skip) for row in SEQUENCES] == expected
            assert fast_batch_decode(tokenizer, SEQUENCES, skip) == tokenizer.batch_decode(
                SEQUENCES, skip_special_tokens=skip
            )


@pytest.mark.parametrize("override", ["adjacent", "public", "batch", "mixed"])  # type: ignore[misc]
def test_custom_sid_decoders(override: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"prompt": 0})),
        pad_token="<pad>",
        clean_up_tokenization_spaces=False,
    )
    assert get_native_decode(tokenizer) is not None
    private_decode = tokenizer._decode
    public_decode = tokenizer.decode
    public_batch = tokenizer.batch_decode

    def join_markers(*args: Any, **kwargs: Any) -> str:
        text: str = private_decode(*args, **kwargs)
        if override == "mixed":
            return text.replace("prompt <", "prompt<")
        return text.replace("> <", "><")

    def decode(token_ids: list[int], **kwargs: Any) -> str:
        text: str = public_decode(token_ids, **kwargs)
        return text.replace("<pad>", "").replace("> <", "><")

    def batch_decode(rows: list[list[int]], **kwargs: Any) -> list[str]:
        if override == "public":
            return [decode(row, **kwargs) for row in rows]
        return [text.replace("> <", "><") for text in public_batch(rows, **kwargs)]

    if override in ("adjacent", "mixed"):
        monkeypatch.setattr(tokenizer, "_decode", join_markers)
    else:
        if override == "public":
            monkeypatch.setattr(tokenizer, "decode", decode)
        monkeypatch.setattr(tokenizer, "batch_decode", batch_decode)

    tokenizer.add_tokens(SID_MARKERS, special_tokens=True)
    ids = tokenizer.convert_tokens_to_ids(SID_MARKERS)
    rows = [ids, [0, *ids, 0]]
    for skip in (False, True):
        for row in rows:
            assert fast_decode(tokenizer, row, skip) == tokenizer.decode(
                row, skip_special_tokens=skip
            )
        expected = tokenizer.batch_decode(
            rows, skip_special_tokens=skip, clean_up_tokenization_spaces=False
        )
        assert (
            fast_batch_decode(tokenizer, rows, skip, clean_up_tokenization_spaces=False) == expected
        )
        if not skip and override != "mixed":
            assert expected[0] == "".join(SID_MARKERS)
    assert get_native_decode(tokenizer) is None


def test_custom_join_after_unrelated_special_tokens() -> None:
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    class CustomJoin(PreTrainedTokenizerFast):  # type: ignore[misc]
        def _decode(self, *args: Any, **kwargs: Any) -> str:
            text: str = super()._decode(*args, **kwargs)
            return text.replace(" ".join(SID_MARKERS), "".join(SID_MARKERS))

    tokenizer = CustomJoin(
        tokenizer_object=Tokenizer(models.WordLevel(VOCAB)),
        clean_up_tokenization_spaces=False,
    )
    tokenizer.add_tokens([f"<other_{i}>" for i in range(16)], special_tokens=True)
    tokenizer.add_tokens(SID_MARKERS, special_tokens=True)
    ids = tokenizer.convert_tokens_to_ids(SID_MARKERS)
    assert fast_decode(tokenizer, [0]) == tokenizer.decode([0])
    for skip in (False, True):
        expected = tokenizer.decode(ids, skip_special_tokens=skip)
        assert expected == ("" if skip else "".join(SID_MARKERS))
        assert fast_decode(tokenizer, ids, skip) == expected
        assert fast_batch_decode(tokenizer, [ids], skip, clean_up_tokenization_spaces=False) == [
            expected
        ]
    assert get_native_decode(tokenizer) is None


def test_inherited_batch_respects_new_class_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    class Join(PreTrainedTokenizerFast):  # type: ignore[misc]
        pass

    def decode(self: Join, token_ids: list[int], **kwargs: Any) -> str:
        text: str = PreTrainedTokenizerFast.decode(self, token_ids, **kwargs)
        return text.replace("> <", "><")

    backend = Tokenizer(models.WordLevel({"<a>": 0, "<b>": 1}))
    original = Join(tokenizer_object=backend, clean_up_tokenization_spaces=False)
    assert get_native_decode(original) is not None
    assert fast_batch_decode(original, [[0, 1]]) == ["<a> <b>"]
    monkeypatch.setattr(Join, "decode", decode)
    tokenizer = Join(tokenizer_object=backend, clean_up_tokenization_spaces=False)
    assert fast_decode(tokenizer, [0, 1]) == "<a><b>"
    tokenizer.add_tokens(["<end>"], special_tokens=True)
    rows = [[0, 1], [1, 0, tokenizer.convert_tokens_to_ids("<end>")]]
    for skip in (False, True):
        assert fast_batch_decode(tokenizer, rows, skip) == [
            tokenizer.decode(row, skip_special_tokens=skip) for row in rows
        ]


def test_batch_without_skip_flag_uses_public_decode() -> None:
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast
    from vllm.tokenizers.hf import maybe_make_thread_pool

    class ShortBatch(PreTrainedTokenizerFast):  # type: ignore[misc]
        def batch_decode(self, rows: list[list[int]]) -> list[str]:
            return list(self._tokenizer.decode_batch(rows))

    backend = Tokenizer(models.WordLevel({"<start>": 0, "item": 1, "<end>": 2}))
    backend.decoder = decoders.Fuse()
    tokenizer = ShortBatch(tokenizer_object=backend, clean_up_tokenization_spaces=False)
    tokenizer.add_tokens(["<start>", "<end>"], special_tokens=True)
    rows = [[0, 1, 2]]
    for pooled in (False, True):
        if pooled:
            maybe_make_thread_pool(tokenizer)
        for skip, expected in ((False, "<start>item<end>"), (True, "item")):
            assert fast_batch_decode(tokenizer, rows, skip) == [expected]
            assert fast_batch_decode(tokenizer, rows, skip, clean_up_tokenization_spaces=False) == [
                expected
            ]


def test_pool_forwards_only_supported_decoder_keywords() -> None:
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from vllm.tokenizers.hf import get_cached_tokenizer, maybe_make_thread_pool

    class Minimal(PreTrainedTokenizerFast):  # type: ignore[misc]
        def decode(self, ids: list[int], *, clean_up_tokenization_spaces: bool = True) -> str:
            return str(ids[0]) if clean_up_tokenization_spaces else f"raw-{ids[0]}"

        def batch_decode(self, rows: list[list[int]]) -> list[str]:
            return ["batch-" + self.decode(row) for row in rows]

    tokenizer = get_cached_tokenizer(Minimal(tokenizer_object=Tokenizer(models.WordLevel(VOCAB))))
    for pooled in (False, True):
        if pooled:
            maybe_make_thread_pool(tokenizer)
        assert fast_decode(tokenizer, [0]) == "0"
        assert fast_batch_decode(tokenizer, [[0], [1]]) == ["batch-0", "batch-1"]

        assert fast_batch_decode(tokenizer, [[0]], clean_up_tokenization_spaces=False) == ["raw-0"]


def test_inherited_batch_on_python_tokenizer() -> None:
    from transformers import ByT5Tokenizer

    class Join(ByT5Tokenizer):  # type: ignore[misc]
        def decode(self, token_ids: list[int], **kwargs: Any) -> str:
            text: str = super().decode(token_ids, **kwargs)
            return text.replace(" ", "")

    tokenizer = Join(extra_ids=0)
    ids = tokenizer.encode("A B", add_special_tokens=False)
    assert fast_batch_decode(tokenizer, [ids]) == ["AB"]


def test_inherited_batch_preserves_omitted_cleanup() -> None:
    import inspect

    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    class Join(PreTrainedTokenizerFast):  # type: ignore[misc]
        def _decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
            text: str = super()._decode(token_ids, skip_special_tokens=skip_special_tokens)
            return text.replace("> <", "><")

    tokenizer = Join(tokenizer_object=Tokenizer(models.WordLevel({"<a>": 0, "<b>": 1})))
    # Transformers 4 always forwards cleanup, even in the public single
    # call. Preserve that error instead of bypassing the wrapper.
    if "clean_up_tokenization_spaces" in inspect.signature(tokenizer.decode).parameters:
        with pytest.raises(TypeError, match="clean_up_tokenization_spaces"):
            tokenizer.decode([0, 1], skip_special_tokens=False)
        with pytest.raises(TypeError, match="clean_up_tokenization_spaces"):
            fast_batch_decode(tokenizer, [[0, 1]])
    else:
        assert tokenizer.decode([0, 1], skip_special_tokens=False) == "<a><b>"
        assert fast_batch_decode(tokenizer, [[0, 1]]) == ["<a><b>"]
