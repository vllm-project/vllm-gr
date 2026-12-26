# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Codebook indices to token IDs, with small Hugging Face tokenizers."""

import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from vllm_gr.sid_tokens import sid_token_ids

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _tokenizer(*tokens: str, unk: str | None = None) -> Any:
    """Token IDs are 1, 2, ... in the given order; ``<unk>`` is 0."""
    model = Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>"))
    model.add_tokens(list(tokens))
    return PreTrainedTokenizerFast(tokenizer_object=model, unk_token=unk)


def test_each_position_uses_its_own_tokens_in_input_order() -> None:
    tokenizer = _tokenizer("<s_c_0>", "<s_a_7>", "<s_b_1>", "<s_a_2>", "<s_c_9>", "<s_b_0>")
    sids = [(7, 0, 9), (2, 1, 0), (7, 0, 9)]
    for value in (sids, np.array(sids, dtype=np.uint64)):
        ids = sid_token_ids(tokenizer, value)
        assert ids.dtype == np.int32
        assert ids.tolist() == [[2, 6, 5], [4, 3, 1], [2, 6, 5]]
    assert sid_token_ids(tokenizer, []).shape == (0, 3)


def test_formats_set_the_sid_length() -> None:
    formats = ("<a_{}>", "<b_{}>", "<c_{}>", "<d_{}>")
    tokenizer = _tokenizer("<a_1>", "<b_1>", "<c_1>", "<d_1>")
    ids = sid_token_ids(tokenizer, np.ones((2, 4), dtype=np.int64), formats)
    assert ids.tolist() == [[1, 2, 3, 4]] * 2


@pytest.mark.parametrize("unk", [None, "<unk>"])  # type: ignore[misc]
@pytest.mark.parametrize("index", [5, -1])  # type: ignore[misc]
def test_an_index_without_a_token_is_refused(unk: str | None, index: int) -> None:
    tokenizer = _tokenizer("<s_a_0>", "<s_b_0>", "<s_b_1>", "<s_c_0>", unk=unk)
    with pytest.raises(ValueError, match=rf"no token '<s_b_{index}>' for SID position 1"):
        sid_token_ids(tokenizer, [(0, 0, 0), (0, index, 0), (0, 1, 0)])


@pytest.mark.parametrize(  # type: ignore[misc]
    "sids",
    [
        [(1, 2)],
        [1, 2, 3],
        [[]],
        [(1.0, 2.0, 3.0)],
        [(True, True, True)],
        [(7, False, 9)],  # NumPy alone would read this as (7, 0, 9)
        [(7, np.False_, 9)],
        [(1, 2, 3), (1,)],
    ],
)
def test_other_shapes_and_types_are_refused(sids: Any) -> None:
    with pytest.raises(ValueError, match=r"^sids must be .* shape \[n, 3\]"):
        sid_token_ids(_tokenizer(), sids)


def test_a_client_needs_neither_torch_nor_vllm() -> None:
    code = "import sys; sys.modules.update(torch=None, vllm=None); import vllm_gr.sid_tokens"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
