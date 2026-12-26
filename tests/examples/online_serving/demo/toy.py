# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""A made-up model for the demo, unlike MiniOneRec on purpose: codes of two tokens, twelve
beams, four purchases at most. ``Backend`` answers in place of vLLM-GR.
"""

import argparse
import random
import time
from collections.abc import Callable, Sequence
from typing import Any

from examples.online_serving.demo.recommender import Recommender
from vllm_gr.sampling_params import BeamSearchParams


class Tokenizer:
    def decode(self, ids: Sequence[int]) -> str:
        return "".join(f"<{i}>" for i in ids)


class Model(Recommender):  # type: ignore[misc]
    name = "Toy"
    store = "Fruit stand"
    tokenizer = Tokenizer()
    params = BeamSearchParams(beam_width=12, max_tokens=2, temperature=0.0)
    max_history = 4
    rule_note = "Often, none are."
    shelf = (0, 1, 2)
    examples = ({"history": [3, 4, 5], "next": 6}, {"history": [7, 8], "next": 0})

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--fruits", type=int, default=16)

    def __init__(self, args: argparse.Namespace) -> None:
        self.items = [
            {"title": f"Fruit {i}", "code": f"<{100 + i // 4}><{200 + i % 4}>"}
            for i in range(args.fruits)
        ]
        self.items.append({"title": "Twin of fruit 9", "code": self.items[9]["code"]})
        self.items.append({"title": "<b>Fig</b><img src=x onerror=alert(1)>", "code": "<104><200>"})

    def prompt(self, codes: Sequence[str]) -> tuple[str, list[int]]:
        text = "".join(codes)
        return text, [int(token) for token in text.strip("<>").split("><")]


class Backend:
    """Twelve beams that depend on the prompt alone. With ``mode`` none, a third are no item."""

    def __init__(self, mode: str) -> None:
        self.mode, self.asked = mode, 0
        self.delay: Callable[[], float] = lambda: 0.0

    def ask(
        self, ids: list[int], params: BeamSearchParams
    ) -> tuple[list[list[int]], dict[str, Any]]:
        self.asked += 1
        time.sleep(self.delay())
        codes = [[100 + i // 4, 200 + i % 4] for i in range(max(17, params.beam_width + 1))]
        beams = random.Random(str(ids)).sample(codes, params.beam_width)
        if self.mode == "none":
            beams = [[a, 999] if a == 101 else [a, b] for a, b in beams]
        return beams, {"ms": 1.5, "rpc": "toy", "request": {"ids": ids}, "reply": {}}
