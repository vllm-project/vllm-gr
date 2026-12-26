# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""MiniOneRec for the demo, built from the parts of ``benchmarks/minionerec``."""

import argparse
import html
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from transformers import AutoTokenizer

from benchmarks.minionerec import upstream
from benchmarks.minionerec.prompts import INSTRUCTION, prompt_ids, user_prompt
from benchmarks.minionerec.run import beam_params
from examples.online_serving.demo.recommender import Recommender

# Rows of the test files, picked by hand for shelves and lists that are easy to follow. In both
# stores, the next purchase of one shopper in six is in the top 10, as in the whole test data.
EXAMPLES = {
    "Office_Products": (4357, 4622, 2632, 4160, 3660, 2301),
    "Industrial_and_Scientific": (3638, 1559, 2123, 806, 1223, 3319),
}

# The share of the top 10 that is not a product without the Constraint Table, on 200 random test
# rows of each store.
NOT_PRODUCTS = {"Office_Products": 78, "Industrial_and_Scientific": 75}


class Model(Recommender):
    """``shelf`` is the most frequent product of each of the most frequent first-level codes
    in the test histories: a few common products that differ.
    """

    name = "MiniOneRec"
    note = (
        "On MiniOneRec's public test data, the shopper's next purchase is among the top 10 "
        "about one time in six."
    )
    examples_note = "A hand-picked sample."
    credit = "Products and histories: Amazon review data 2018 (Ni, Li and McAuley, EMNLP 2019)."
    params = beam_params()

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--work", type=Path, required=True, help="prepare.py's output folder")
        parser.add_argument("--minionerec-dir", type=Path, required=True, help="the checkout")

    def __init__(self, args: argparse.Namespace) -> None:
        prepared = json.loads((args.work / "prepare.json").read_text(encoding="utf-8"))
        category = prepared["category"]
        self.store = category.replace("_", " ")
        self.rule_note = (
            f"On average, {NOT_PRODUCTS[category]}% are not products (200 random test shoppers)."
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(args.work / "model"))
        rows = upstream.read_info(upstream.info_path(args.minionerec_dir, category))
        self.items = [{"title": html.unescape(row.title), "code": row.sid} for row in rows]
        position: dict[str, int] = {}  # a few products share a code: the first stands for all
        for i, row in enumerate(rows):
            position.setdefault(row.sid, i)

        tests = upstream.read_test_rows(upstream.eval_csv_path(args.minionerec_dir, category))
        self.examples = [
            {"history": [position[s] for s in t.history], "next": position[t.target]}
            for t in (tests[row] for row in EXAMPLES[category])
        ]
        groups: dict[str, Counter[str]] = {}
        for sid in (sid for t in tests for sid in t.history):
            groups.setdefault(sid.split("<b_")[0], Counter())[sid] += 1
        common = sorted(groups.values(), key=Counter.total, reverse=True)[:8]
        self.shelf = [position[group.most_common(1)[0][0]] for group in common]

    def prompt(self, codes: Sequence[str]) -> tuple[str, list[int]]:
        return INSTRUCTION + user_prompt(codes), prompt_ids(self.tokenizer, codes)
