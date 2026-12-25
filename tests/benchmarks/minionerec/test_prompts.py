# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest

from benchmarks.minionerec.prompts import INSTRUCTION, encode, prompt_ids, user_prompt

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class LengthTokenizer:
    """Encodes any text as [BOS, len(text), EOS], so expected ids are easy to hand-check."""

    def __init__(self, bos_token_id: int | None = 1, eos_token_id: int = 2, repeat: int = 1):
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.repeat = repeat

    def encode(self, text: str) -> list[int]:
        bos = [] if self.bos_token_id is None else [self.bos_token_id] * self.repeat
        return [*bos, len(text), *[self.eos_token_id] * self.repeat]


def test_user_prompt_joins_history() -> None:
    assert user_prompt(["<a_1><b_2><c_3>", "<a_4><b_5><c_6>"]) == (
        "### User Input: \nCan you predict the next possible item the user may expect, given "
        "the following chronological interaction history: <a_1><b_2><c_3>, <a_4><b_5><c_6>"
        "\n\n### Response:\n"
    )


def test_prompt_ids_encode_instruction_and_user_text_separately() -> None:
    history = ["<a_1><b_2><c_3>"]
    ids = prompt_ids(LengthTokenizer(), history)
    assert ids == [1, len(INSTRUCTION), len(user_prompt(history))]


def test_encode_strips_repeated_bos_and_eos() -> None:
    assert encode(LengthTokenizer(repeat=3), "abcd", bos=False) == [4]
    assert encode(LengthTokenizer(repeat=3), "abcd", bos=True) == [1, 4]


def test_encode_without_bos_id_adds_none() -> None:
    assert encode(LengthTokenizer(bos_token_id=None), "abcd", bos=True) == [4]
