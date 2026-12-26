# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""What the demo needs to know about a recommendation model.

To show another model, write a file with a ``Model`` class that extends ``Recommender`` and
start ``server.py --model`` with its name. ``minionerec.py`` is a complete example.
"""

import argparse
from collections.abc import Sequence
from typing import Any

from vllm_gr.sampling_params import BeamSearchParams


class Recommender:
    # Every model sets these, here or in ``__init__``.
    name: str  # the model, as the page names it
    store: str  # the catalog, as the page names it
    items: list[dict[str, str]]  # {"title", "code"}: code is the item's semantic ID as text
    tokenizer: Any
    params: BeamSearchParams

    # These have defaults.
    max_history = 10  # only this many of the latest items are sent
    shelf: Sequence[int] = range(8)  # positions in ``items`` to offer before a search
    examples: Sequence[dict[str, Any]] = ()  # {"history": positions, "next": position}
    examples_note = ""  # how the examples were picked, in a few words
    note = ""  # how good the model is, in one sentence with its source
    rule_note = ""  # how many answers are not products without the Constraint Table, the same way
    credit = ""  # where the items and histories come from

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        """Add the command line options that ``__init__`` reads."""

    def __init__(self, args: argparse.Namespace) -> None:
        raise NotImplementedError

    def prompt(self, codes: Sequence[str]) -> tuple[str, list[int]]:
        """The prompt for a history, oldest first: as text, and as the token ids to send."""
        raise NotImplementedError

    def read(self, beams: list[list[int]]) -> list[str]:
        """The codes the model wrote. ``beams`` holds the generated tokens, best first."""
        return [self.tokenizer.decode(beam) for beam in beams]
