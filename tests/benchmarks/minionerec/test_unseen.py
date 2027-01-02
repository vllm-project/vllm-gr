# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.minionerec import unseen, upstream
from benchmarks.minionerec.compare import pairs_digest
from benchmarks.minionerec.upstream import EvalRow
from tests.benchmarks.minionerec.test_compare import pin_users

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

CAT = "Office_Products"
SIDS = [f"<a_{i}><b_{i}><c_{i}>" for i in range(100)]
TARGET, SEEN, OTHER = SIDS[0], SIDS[1:11], SIDS[11:100]


def record(row: int, predict: list[str], target: str = TARGET) -> dict[str, Any]:
    return {"row": row, "output": target + "\n", "predict": predict}


def report(
    rows: list[EvalRow], cand: list[dict[str, Any]], ref: list[dict[str, Any]]
) -> dict[str, Any]:
    with pytest.MonkeyPatch.context() as patch:
        pin_users(patch, [row.user_id for row in rows])
        result: dict[str, Any] = unseen.unseen_report(cand, ref, rows, category=CAT)
    return result


def test_shares_count_the_seen_sids_that_each_side_recommends() -> None:
    rows = [EvalRow(SEEN[:2], TARGET, "u1"), EvalRow(SEEN[:1], TARGET, "u1")]
    cand = [record(0, [*SEEN[:2], *OTHER[:18]]), record(1, [OTHER[0], SEEN[0], *OTHER[1:19]])]
    ref = [record(0, OTHER[:20]), record(1, [*OTHER[:19], SEEN[0]])]
    got = report(rows, cand, ref)
    assert got["candidate"]["seen"] == {
        "top1": 1 / 2, "top10": 3 / 20, "rows_with_seen_in_top10": 1.0, "fewest_left": 18,
    }  # fmt: skip
    assert got["reference"]["seen"] == {
        "top1": 0.0, "top10": 0.0, "rows_with_seen_in_top10": 0.0, "fewest_left": 19,
    }  # fmt: skip


def test_a_target_below_seen_sids_moves_up_when_they_are_removed() -> None:
    # Ten seen SIDs, then the target: rank 11 as returned, rank 1 without them.
    cand = [record(0, [*SEEN, TARGET, *OTHER[:39]])]
    ref = [record(0, [OTHER[0], SEEN[0], TARGET, *OTHER[1:48]])]
    got = report([EvalRow(SEEN, TARGET, "u1")], cand, ref)
    assert got["candidate"]["as_returned"]["HR@10"] == 0.0
    assert got["candidate"]["seen_removed"]["HR@1"] == 1.0
    assert got["reference"]["seen_removed"]["HR@1"] == 0.0
    assert got["reference"]["seen_removed"]["HR@3"] == 1.0
    assert got["diff"]["HR@1"]["mean"] == 1.0 and got["diff"]["HR@1"]["ci95"] == [1.0, 1.0]


def test_rows_whose_target_was_already_seen_are_counted_but_not_scored() -> None:
    rows = [EvalRow([TARGET], TARGET, "u1"), EvalRow(SEEN[:1], TARGET, "u1")]
    # Ten each: the row that is not scored has nine left, and that must not cost K=10.
    hit, miss = [TARGET, *OTHER[:9]], OTHER[:10]
    got = report(rows, [record(0, hit), record(1, miss)], [record(0, hit), record(1, hit)])
    assert (got["rows"], got["unseen_target_rows"]) == (2, 1)
    assert got["candidate"]["as_returned"]["HR@10"] == 0.0
    assert got["reference"]["as_returned"]["HR@10"] == 1.0
    seen = got["candidate"]["seen"]  # the shares cover every row
    assert (seen["top1"], seen["fewest_left"]) == (1 / 2, 9)


def test_only_repeat_targets_leave_nothing_to_score() -> None:
    side = [record(0, OTHER[:20])]
    with pytest.raises(ValueError, match="every target is already in its history"):
        report([EvalRow([TARGET], TARGET, "u1")], side, side)


def test_k_above_the_fewest_sids_left_is_dropped() -> None:
    side = [record(0, [*SEEN[:3], *OTHER[:47]])]  # 47 left: no K=50
    got = report([EvalRow(SEEN[:3], TARGET, "u1")], side, side)
    assert got["ks"] == [1, 3, 5, 10, 20]
    assert set(got["candidate"]["as_returned"]) == set(got["candidate"]["seen_removed"])


def test_a_subset_run_uses_the_history_of_its_own_rows() -> None:
    rows = [EvalRow([], TARGET, "u1"), EvalRow([], TARGET, "u1"), EvalRow(SEEN[:1], TARGET, "u1")]
    predict = [SEEN[0], *OTHER[:19]]
    got = report(rows, [record(2, predict)], [record(i, predict) for i in range(3)])
    assert got["rows"] == 1 and got["candidate"]["seen"]["top1"] == 1.0


def test_bootstrap_keeps_one_users_rows_together_after_filtering() -> None:
    rows = [
        EvalRow([], TARGET, "omitted"),
        EvalRow([], TARGET, "same"),
        EvalRow([TARGET], TARGET, "seen"),
        EvalRow([], TARGET, "same"),
    ]
    hit, miss = [TARGET, *OTHER[:9]], OTHER[:10]
    cand = [record(3, miss), record(2, hit), record(1, hit)]
    ref = [record(i, miss) for i in range(4)]
    got = report(rows, cand, ref)
    assert got["paired_users"] == 1
    assert got["diff"]["HR@10"]["ci95"] == [0.5, 0.5]


def test_a_history_file_of_another_split_is_refused() -> None:
    side = [record(0, OTHER[:20])]
    with pytest.raises(ValueError, match="row 0: the test CSV has target"):
        report([EvalRow([], OTHER[0], "u1")], side, side)
    with pytest.raises(ValueError, match="row 0: not in the test CSV"):
        report([], side, side)


def test_a_file_without_row_labels_must_hold_the_pinned_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Two users with one target: only the input tells whose row it is.
    rows = [EvalRow(SEEN[:1], TARGET, "u1"), EvalRow(SEEN[1:2], TARGET, "u2")]
    cand = [record(i, OTHER[:20]) for i in range(2)]
    ref = [
        {"input": f"user {i}", "output": TARGET, "predict": [SEEN[i], *OTHER[:19]]}
        for i in range(2)
    ]
    monkeypatch.setitem(upstream.TEST_PAIRS_SHA256, CAT, pairs_digest(ref))
    assert report(rows, cand, ref)["reference"]["seen"]["top1"] == 1.0
    for some in (cand, cand[:1]):  # a subset too: the reference still covers the split
        with pytest.raises(ValueError, match="the reference has no 'row' labels and differs"):
            report(rows, some, ref[::-1])
    with pytest.raises(ValueError, match="the candidate has no 'row' labels and differs"):
        report(rows, ref[::-1], ref)


def test_cli_reads_the_histories_and_writes_both_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = upstream.eval_csv_path(tmp_path, CAT)
    csv_path.parent.mkdir(parents=True)
    pin_users(monkeypatch, ["u1"])
    csv_path.write_text(f"user_id,item_sid,history_item_sid\nu1,{TARGET},\"['{SEEN[0]}']\"\n")
    monkeypatch.setattr(upstream, "check_checkout", lambda path: None)
    (tmp_path / "side.json").write_text(json.dumps([record(0, [SEEN[0], TARGET, *OTHER[:18]])]))
    unseen.main(
        [
            "--candidate", str(tmp_path / "side.json"),
            "--reference", str(tmp_path / "side.json"),
            "--minionerec-dir", str(tmp_path),
            "--category", CAT,
            "--out-dir", str(tmp_path / "out"),
        ]
    )  # fmt: skip
    got = json.loads((tmp_path / "out" / "unseen.json").read_text())
    assert got["candidate"]["seen_removed"]["HR@1"] == 1.0
    text = (tmp_path / "out" / "unseen.md").read_text()
    text.encode("ascii")
    assert "| Candidate | 100.0% | 10.0% | 100.0% | 19 |" in text
    assert "| HR@1 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | +0.00 | [+0.00, +0.00] |" in text
