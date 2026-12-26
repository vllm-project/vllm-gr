# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Adapted from https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/data.py

"""MiniOneRec's evaluation prompt: ``EvalSidDataset.pre`` and ``get_history``,
``BaseDataset.generate_prompt`` and ``Tokenizer.encode``."""

from collections.abc import Sequence
from typing import Any

# EvalSidDataset.pre, trailing space and blank lines included.
INSTRUCTION = (
    "Below is an instruction that describes a task, paired with an input that provides "
    "further context. Write a response that appropriately completes the request. \n\n"
    "### Instruction:\nCan you predict the next possible item that the user may expect?\n\n"
)


def user_prompt(history: Sequence[str]) -> str:
    text = (
        "Can you predict the next possible item the user may expect, given the following "
        "chronological interaction history: " + ", ".join(history)
    )
    return "### User Input: \n" + text + "\n\n### Response:\n"


def encode(tokenizer: Any, text: str, *, bos: bool) -> list[int]:
    """``Tokenizer.encode`` with ``eos=False``: drop every leading BOS and trailing EOS,
    then prepend one BOS when asked and the tokenizer has one."""
    bos_id, eos_id = tokenizer.bos_token_id, tokenizer.eos_token_id
    ids = list(tokenizer.encode(text))
    start, end = 0, len(ids)
    while start < end and ids[start] == bos_id:
        start += 1
    while start < end and ids[end - 1] == eos_id:
        end -= 1
    ids = ids[start:end]
    return [bos_id] + ids if bos and bos_id is not None else ids


def prompt_ids(tokenizer: Any, history: Sequence[str]) -> list[int]:
    """The ids MiniOneRec feeds the model: two separate encodes, joined."""
    return encode(tokenizer, INSTRUCTION, bos=True) + encode(
        tokenizer, user_prompt(history), bos=False
    )
