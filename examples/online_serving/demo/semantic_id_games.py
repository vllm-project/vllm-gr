# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""A second model for the demo: Eugene Yan's Semantic ID recommender for video games.

Its codes have four tokens, and a Constraint Table holds three. The fourth only tells products
apart that share the first three, so the search stops after three. Products that share them are
one answer, and the most bought one stands for all.

    python -m examples.online_serving.demo.semantic_id_games --work W

reads ``items.parquet``, ``purchases.csv`` and ``model/`` in W, and writes ``items.json``, the
Constraint Table and ``server.yaml`` there.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import regex as re
import yaml
from transformers import AutoTokenizer

from benchmarks.minionerec.run import beam_params, engine_kwargs, gr_config
from examples.online_serving.demo.recommender import Recommender
from tools.constraints.build_constraint_table import build_constraint_table
from tools.constraints.build_constraint_triples import process_catalog

# The system prompt of the model's own demo (semantic-ids-llm, demo.ipynb).
SYSTEM = (
    "Qwen, you are a helpful AI assistant that understands and works with semantic IDs for"
    " product recommendations.\n\nSemantic IDs are hierarchical identifiers in the format"
    " <|sid_start|><|sid_0|><|sid_256|><|sid_512|><|sid_768|><|sid_end|> that encode product"
    " information and relationships."
)
# Purchases go into the prompt by their first three tokens and the most common fourth one: every
# code has a product with it. Products that share the three give the same prompt (see README.md).
FOURTH = "<|sid_768|>"

# Shoppers of the test file, picked by hand: what they bought, and what they bought next.
EXAMPLES = (
    ("B001EYUPMY B087SHFL9B B07VGRJDFY B07D3JSZ8F B08JHX17ZZ", "B094YHB1QK"),
    ("B001MIZNGK B008I6KLXE B00347AJWK", "B003DKJAY6"),
    ("B000N5Z2L4 B07F83P199 B071WNSD3Q B09JDDBX8R", "B07WG487P9"),
    ("B08LWZKT3K B0C5K4M7WJ B0B6HPDH51", "B08KFZQHB3"),
    ("B07MDJN1BF B0BGYD6GM9 B07STR3G1D B084Q9VZ71", "B0BZFWMYSQ"),
    ("B003JVCA9Q B00267S2A0 B002I0J4VQ B07VLCRZ21", "B07WWJDWY3"),
)
# Often bought products that differ.
SHELF = "B087NNPYP3 B00C1TTF86 B077GG9D5D B0C5K4M7WJ B00E4MQODC B07PZ8NZSZ B072V478NR B00DC7G2W8"


def read_items(table: Path, purchases: Path) -> list[dict[str, str]]:
    """The item table, with the most bought product of a code before the others that share it."""
    items = pd.read_parquet(table)
    bought = pd.read_csv(purchases, usecols=["parent_asin"])["parent_asin"].value_counts()
    items["bought"] = items["parent_asin"].map(bought).fillna(0)
    items["code"] = ["".join(re.findall(r"<\|sid_\d+\|>", sid)[:3]) for sid in items["semantic_id"]]
    items = items.sort_values(["code", "bought", "semantic_id"], ascending=[True, False, True])
    columns = {"title": items["title"], "code": items["code"], "asin": items["parent_asin"]}
    return pd.DataFrame(columns).to_dict("records")


class Model(Recommender):
    name = "Semantic ID Qwen3 8B"
    store = "Video Games"
    note = (  # 3,000 shoppers of the test file, products with an equal code counted as one
        "On purchases made after its training data ends, the shopper's next purchase is among the "
        "top 10 about one time in 27. Four in ten of those products have no purchase in that data."
    )
    examples_note = "A hand-picked sample."
    credit = (
        "Model and product codes: Eugene Yan. "
        "Products and histories: Amazon Reviews 2023 (Hou et al., 2024)."
    )
    params = beam_params()

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--work", type=Path, required=True, help="holds model/ and the items")

    def __init__(self, args: argparse.Namespace) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(str(args.work / "model"))
        self.items = json.loads((args.work / "items.json").read_text(encoding="utf-8"))
        position = {item["asin"]: i for i, item in enumerate(self.items)}
        self.examples = [
            {"history": [position[asin] for asin in history.split()], "next": position[target]}
            for history, target in EXAMPLES
        ]
        self.shelf = [position[asin] for asin in SHELF.split()]

    def prompt(self, codes: Sequence[str]) -> tuple[str, list[int]]:
        bought = ", ".join(f"<|sid_start|>{code}{FOURTH}<|sid_end|>" for code in codes)
        chat = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"User: {bought}\n<|rec|>"},
        ]
        text = self.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        text += "<|sid_start|>"  # the answer always opens like this: search the code itself
        return text, self.tokenizer.encode(text, add_special_tokens=False)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the items, the Constraint Table and the settings for ``vllm serve --gr --grpc``."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    Model.add_arguments(parser)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    args = parser.parse_args(argv)
    work: Path = args.work.resolve()
    items = read_items(work / "items.parquet", work / "purchases.csv")
    (work / "items.json").write_text(json.dumps(items), encoding="utf-8")
    codes = dict.fromkeys(item["code"] for item in items)
    catalog = [["<|sid_start|>", *re.findall(r"<[^>]+>", code), "<|sid_end|>"] for code in codes]
    (work / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    process_catalog(
        str(work / "catalog.json"),
        str(work / "constraint_triples.json"),
        begin_token="<|sid_start|>",
        end_token="<|sid_end|>",
    )
    table = work / "constraint_table.safetensors"
    artifact, tokenizer, _ = build_constraint_table(
        triples_path=work / "constraint_triples.json",
        model=str(work / "model"),
        revision=None,
        output_path=table,
    )
    settings = engine_kwargs(
        work / "model",
        gr_config(table, {"artifact": artifact, "tokenizer": tokenizer}, [1], enforce_eager=False),
        batch_size=1,
        longest_prompt=512,
        max_model_len=1024,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=False,
    )
    (work / "server.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    print(f"{len(items)} products, {len(codes)} codes; wrote {work / 'server.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
