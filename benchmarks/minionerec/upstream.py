# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Facts about upstream MiniOneRec; standard library plus ``regex`` only."""

import ast
import csv
import hashlib
import subprocess
from pathlib import Path
from typing import NamedTuple

import regex as re

MINIONEREC_URL = "https://github.com/AkaliKong/MiniOneRec"
MINIONEREC_COMMIT = "0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1"
HF_REPO = "kkknight/MiniOneRec"
HF_REVISION = "365a03fc6601ed36abd69cc9a0a59025a3d31cdc"
CATEGORIES = {"Office_Products": "Office_ckpt", "Industrial_and_Scientific": "Industrial_ckpt"}
TEST_ROWS = {"Office_Products": 4866, "Industrial_and_Scientific": 4533}  # full test splits
# compare.pairs_digest of each full test split: every row's history and target, in order.
TEST_PAIRS_SHA256 = {
    "Office_Products": "1a149b75bdf8e6255bb68954fd12893f23dc1696af63cc9e186db07191481fbb",
    "Industrial_and_Scientific": "110d28ceb7b6ee6fdd237aae7351887f61b193706bec21015e542c96959c438d",
}
# SHA-256 of json.dumps(user_ids) in test CSV order at MINIONEREC_COMMIT.
TEST_USERS_SHA256 = {
    "Office_Products": "b88eec7a8c07221ebd9c2230a2dcd965ade990739f365048ed4d7ce2f5dd2d21",
    "Industrial_and_Scientific": "3bdd37a72632a9685c13c246c846ed94cc3b497cdd39ce384bbaa07a9a2a4707",
}
# What loading a checkpoint folder needs. The folders also hold training leftovers (RNG
# states, scheduler, trainer state and arguments, a DeepSpeed script) that are not fetched.
CHECKPOINT_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
# SHA-256 of each model.safetensors at HF_REVISION (its Hugging Face LFS object id).
WEIGHTS_SHA256 = {
    "Office_Products": "69cddd1c19244e6925fcdc073fb54622f1367f749e193949f9456592f6d437fd",
    "Industrial_and_Scientific": "57531f3d80db89634368829980fbf077938e55a2c5c3f028d943e31e0bf86b55",
}
_SID_RE = re.compile(r"^(<a_\d+>)(<b_\d+>)(<c_\d+>)$")


def info_path(minionerec_dir: Path, category: str) -> Path:
    return minionerec_dir / "data/Amazon/info" / f"{category}_5_2016-10-2018-11.txt"


def eval_csv_path(minionerec_dir: Path, category: str) -> Path:
    return minionerec_dir / "data/Amazon/test" / f"{category}_5_2016-10-2018-11.csv"


def checkpoint_dir(hf_dir: Path, category: str) -> Path:
    return hf_dir / CATEGORIES[category]


def checkpoint_patterns(category: str) -> list[str]:
    """``snapshot_download`` patterns for the files of one category's checkpoint folder."""
    return [f"{CATEGORIES[category]}/{name}" for name in CHECKPOINT_FILES]


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class InfoRow(NamedTuple):
    sid: str
    tokens: tuple[str, str, str]
    title: str
    item_id: str


def read_info(path: Path) -> list[InfoRow]:
    """Parse an info file (``<a_i><b_j><c_k>\\ttitle\\titem_id`` lines); errors name ``path:line``."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"{path}: info file is empty")
    rows: list[InfoRow] = []
    for lineno, line in enumerate(lines, start=1):
        fields = line.split("\t")
        if len(fields) != 3:
            raise ValueError(f"{path}:{lineno}: expected 3 tab-separated fields, got {len(fields)}")
        sid = fields[0].strip()
        match = _SID_RE.match(sid)
        if match is None:
            raise ValueError(f"{path}:{lineno}: invalid SID {sid!r}")
        a, b, c = match.groups()
        rows.append(InfoRow(sid, (a, b, c), fields[1], fields[2]))
    return rows


class EvalRow(NamedTuple):
    history: list[str]
    target: str
    user_id: str


def read_test_rows(path: Path) -> list[EvalRow]:
    """Read the test CSV: ``history_item_sid`` is a Python list literal, ``item_sid`` the target."""
    with path.open(encoding="utf-8", newline="") as f:
        return [
            EvalRow(ast.literal_eval(row["history_item_sid"]), row["item_sid"], row["user_id"])
            for row in csv.DictReader(f)
        ]


def _git(minionerec_dir: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(minionerec_dir), *args], capture_output=True, text=True, check=False
    )
    if out.returncode != 0:
        raise SystemExit(f"git {args[0]} failed in {minionerec_dir}: {out.stderr.strip()}")
    return out.stdout.strip()


def check_checkout(minionerec_dir: Path) -> None:
    """Exit unless the checkout is at ``MINIONEREC_COMMIT`` with no tracked file changed."""
    head = _git(minionerec_dir, "rev-parse", "HEAD")
    if head != MINIONEREC_COMMIT:
        raise SystemExit(f"{minionerec_dir} is at {head}, expected {MINIONEREC_COMMIT}")
    changed = _git(minionerec_dir, "status", "--porcelain", "--untracked-files=no")
    if changed:
        raise SystemExit(f"{minionerec_dir} has changed tracked files:\n{changed}")
