# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check that the recipe's prompt token ids equal those of MiniOneRec's ``evaluate.py``.

Run from the vLLM-GR repository root with MiniOneRec's own python (transformers, no
vLLM)::

    python -m benchmarks.minionerec.check_prompts --minionerec-dir MiniOneRec \\
        --category Office_Products --prompts work/prompts.json --tokenizer work/model

``evaluate.py``'s ids come from ``EvalSidDataset`` in MiniOneRec's own ``data.py``.
Prints ``OK: N of N prompts identical`` and exits 0, or the count and up to 5 rows and
exits 1.
"""

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from transformers import AutoTokenizer

from benchmarks.minionerec import upstream

MAX_SHOWN = 5


def reference_prompt_ids(minionerec_dir: Path, category: str, tokenizer: object) -> list[list[int]]:
    """Prompt ids of every test row, as ``evaluate.py`` builds them."""
    sys.path.insert(0, str(minionerec_dir.resolve()))
    try:
        data = importlib.import_module("data")
    finally:
        sys.path.pop(0)
    dataset = data.EvalSidDataset(
        train_file=str(upstream.eval_csv_path(minionerec_dir, category)),
        tokenizer=tokenizer,
        max_len=2560,
        test=True,
        K=0,
        seed=42,
    )
    return [list(dataset[i]["input_ids"]) for i in range(len(dataset))]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minionerec-dir", type=Path, required=True)
    parser.add_argument("--category", choices=sorted(upstream.CATEGORIES), required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args(argv)

    ours = [r["prompt_ids"] for r in json.loads(args.prompts.read_text(encoding="utf-8"))["rows"]]
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer))
    theirs = reference_prompt_ids(args.minionerec_dir, args.category, tokenizer)
    if len(ours) != len(theirs):
        print(f"MISMATCH: {len(ours)} prompts in {args.prompts}, {len(theirs)} in MiniOneRec")
        return 1
    bad = [i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b]
    if bad:
        print(f"MISMATCH: {len(bad)} of {len(ours)} prompts differ")
        for i in bad[:MAX_SHOWN]:
            print(f"  row {i}: {len(ours[i])} ids here, {len(theirs[i])} in MiniOneRec")
        return 1
    print(f"OK: {len(ours)} of {len(ours)} prompts identical")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
