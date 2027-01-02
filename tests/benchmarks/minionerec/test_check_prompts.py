# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import json
import sys
from pathlib import Path

import pytest

from benchmarks.minionerec import check_prompts

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

FAKE_DATA = """
import json
from pathlib import Path

IDS = json.loads((Path(__file__).parent / "ids.json").read_text())


class EvalSidDataset:
    def __init__(self, train_file, tokenizer, max_len, test, K, seed):
        assert test and max_len == 2560 and K == 0 and seed == 42
        self.train_file = train_file

    def __len__(self):
        return len(IDS)

    def __getitem__(self, i):
        return {"input_ids": IDS[i]}
"""


class FakeAutoTokenizer:
    @staticmethod
    def from_pretrained(path: str) -> object:
        return object()


def run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ours: list[list[int]], theirs: list[list[int]]
) -> int:
    mr = tmp_path / "MiniOneRec"
    mr.mkdir()
    (mr / "data.py").write_text(FAKE_DATA, encoding="utf-8")
    (mr / "ids.json").write_text(json.dumps(theirs), encoding="utf-8")
    prompts = tmp_path / "prompts.json"
    rows = [{"row": i, "prompt_ids": ids, "target": "t"} for i, ids in enumerate(ours)]
    prompts.write_text(json.dumps({"category": "Office_Products", "rows": rows}), encoding="utf-8")
    monkeypatch.setattr(check_prompts, "AutoTokenizer", FakeAutoTokenizer)
    monkeypatch.setitem(sys.modules, "data", None)  # undo then removes the imported fake
    monkeypatch.delitem(sys.modules, "data")
    args = ["--minionerec-dir", str(mr), "--category", "Office_Products"]
    return int(check_prompts.main(args + ["--prompts", str(prompts), "--tokenizer", str(tmp_path)]))


def test_identical_prompts_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(tmp_path, monkeypatch, [[1, 2], [1, 3, 4]], [[1, 2], [1, 3, 4]]) == 0
    assert capsys.readouterr().out.strip() == "OK: 2 of 2 prompts identical"


def test_differing_rows_fail_and_are_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ours = [[i] for i in range(10)]
    theirs = [[i + 1] for i in range(10)]
    theirs[0] = [0]
    assert run(tmp_path, monkeypatch, ours, theirs) == 1
    out = capsys.readouterr().out
    assert "9 of 10 prompts differ" in out
    assert out.count("row ") == 5


def test_different_row_counts_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(tmp_path, monkeypatch, [[1]], [[1], [2]]) == 1
    assert capsys.readouterr().out.startswith("MISMATCH")
