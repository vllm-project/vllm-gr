# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.minionerec import upstream
from benchmarks.minionerec.compare import (
    bootstrap_ci,
    compare,
    main,
    pair_rows,
    pairs_digest,
    render_markdown,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

TARGETS = [f"<a_{i}><b_{i}><c_{i}>" for i in range(200)]
CATALOG = set(TARGETS)
USERS = [f"u{i}" for i in range(len(TARGETS))]
CAT = "Office_Products"


def pin_users(monkeypatch: pytest.MonkeyPatch, users: list[str]) -> None:
    digest = hashlib.sha256(json.dumps(users).encode()).hexdigest()
    monkeypatch.setitem(upstream.TEST_USERS_SHA256, CAT, digest)


@pytest.fixture(autouse=True)  # type: ignore[misc]
def full_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(upstream.TEST_ROWS, CAT, len(TARGETS))
    pin_users(monkeypatch, USERS)
    monkeypatch.setitem(upstream.TEST_PAIRS_SHA256, CAT, pairs_digest(sides(set(), set())[1]))


def filler(n: int = 50) -> list[str]:
    return [f"<x_{i}><x_{i}><x_{i}>" for i in range(n)]


def beams(target: str, rank: int | None) -> list[str]:
    out = filler()
    if rank is not None:
        out[rank] = target
    return out


def cand(row: int, target: str, preds: list[str]) -> dict[str, Any]:
    """A run.py record: has a ``row`` key, target followed by a newline."""
    return {"row": row, "output": target + "\n", "predict": preds}


def ref(target: str, preds: list[str]) -> dict[str, Any]:
    """An evaluate.py record: no ``row`` key, indexed by position."""
    return {"input": "prompt", "output": target + "\n", "predict": preds}


def sides(
    cand_hit: set[int], ref_hit: set[int]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """200 rows; each side hits at rank 0 on the rows in its set and misses elsewhere."""
    c = [cand(i, t, beams(t, 0 if i in cand_hit else None)) for i, t in enumerate(TARGETS)]
    r = [ref(t, beams(t, 0 if i in ref_hit else None)) for i, t in enumerate(TARGETS)]
    return c, r


def test_pair_rows_refuses_misaligned_targets_and_missing_rows() -> None:
    with pytest.raises(ValueError, match="row 1: targets differ"):
        pair_rows(
            [cand(0, TARGETS[0], filler()), cand(1, TARGETS[1], filler())],
            [ref(TARGETS[0], filler()), ref(TARGETS[2], filler())],
        )
    with pytest.raises(ValueError, match="row 3: not in the reference"):
        pair_rows([cand(3, TARGETS[0], filler())], [ref(TARGETS[0], filler())])


def test_pair_rows_by_row_key_or_by_position_and_refuses_bad_labels() -> None:
    reference = [ref(t, filler()) for t in TARGETS[:10]]
    pairs = pair_rows([cand(5, TARGETS[5], filler()), cand(7, TARGETS[7], filler())], reference)
    assert [p[1] for p in pairs] == [reference[5], reference[7]]
    plain = [{"output": t + "\n", "predict": filler()} for t in TARGETS[:3]]
    assert len(pair_rows(plain, reference)) == 3
    with pytest.raises(ValueError, match="row 1 .*duplicate"):
        pair_rows([cand(1, TARGETS[1], filler())] * 2, reference)
    with pytest.raises(ValueError, match="row -1 .*negative"):
        pair_rows([cand(-1, TARGETS[0], filler())], reference)
    with pytest.raises(ValueError, match="entry 1: no 'row' key"):
        pair_rows([cand(0, TARGETS[0], filler()), plain[1]], reference)


def test_bootstrap_is_seeded_and_brackets_the_mean() -> None:
    diffs = [0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0] * 5
    users = USERS[: len(diffs)]
    interval = bootstrap_ci(diffs, users, resamples=500, seed=3)
    assert interval == bootstrap_ci(diffs, users, resamples=500, seed=3)
    assert interval != bootstrap_ci(diffs, users, resamples=500, seed=4)
    assert interval == (-0.1, 0.35)  # pins method and stream
    lo, hi = bootstrap_ci(diffs, users, resamples=500)
    assert lo < sum(diffs) / len(diffs) < hi


def test_four_losses_by_one_user_change_the_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    # Moving four hits for one user to rank 11 leaves eleven gains for distinct users.
    losses = set(range(4))
    c, r = sides(losses | set(range(4, 15)), losses)
    for i in losses:
        c[i]["predict"] = beams(TARGETS[i], 10)
    independent = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS)
    assert independent["noninferior_at_10"] is True

    users = ["same"] * 4 + USERS[4:]
    pin_users(monkeypatch, users)
    report = compare(c[::-1], r, catalog=CATALOG, category=CAT, user_ids=users)
    assert report["paired_users"] == 197
    assert report["diff"]["HR@10"]["mean"] == 7 / 200
    # The 2.5th percentile draw includes three copies of the four-row user.
    assert report["diff"]["HR@10"]["ci95"][0] == pytest.approx(-4 / 206)
    assert report["noninferior_at_10"] is False


def test_user_ids_must_match_the_pinned_split() -> None:
    c, r = sides(set(), set())
    with pytest.raises(ValueError, match="user IDs"):
        compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS[::-1])


def test_identical_sides_have_zero_difference_and_pass() -> None:
    hits = set(range(0, 200, 3))
    c, r = sides(hits, hits)
    report = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS, margin_pt=0.5)
    assert report["diff"]["HR@10"]["mean"] == 0.0
    assert report["diff"]["NDCG@10"]["ci95"] == [0.0, 0.0]
    assert report["candidate"]["HR@1"] == pytest.approx(67 / 200)
    assert report["noninferior_at_10"] is True


def test_better_candidate_is_noninferior_and_worse_candidate_is_not() -> None:
    all_rows = set(range(200))
    c, r = sides(all_rows, all_rows - set(range(60)))  # candidate hits 60 more rows
    better = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS, margin_pt=0.5)
    assert better["diff"]["HR@10"]["mean"] == pytest.approx(0.3)
    assert better["noninferior_at_10"] is True
    c, r = sides(all_rows - set(range(60)), all_rows)
    worse = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS, margin_pt=0.5)
    assert worse["diff"]["HR@10"]["mean"] == pytest.approx(-0.3)
    assert worse["noninferior_at_10"] is False
    assert render_markdown(worse).rstrip().endswith(": not shown")
    # a wide margin (in points) accepts it
    wide = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS, margin_pt=50.0)
    assert wide["noninferior_at_10"] is True


def test_verdict_needs_both_hr_and_ndcg_lower_bounds_above_minus_margin() -> None:
    # HR@10 equal on every row, but the candidate ranks the hit lower: only NDCG@10 drops
    targets = TARGETS
    c = [cand(i, t, beams(t, 5)) for i, t in enumerate(targets)]
    r = [ref(t, beams(t, 0)) for t in targets]
    report = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS, margin_pt=0.5)
    assert report["diff"]["HR@10"]["ci95"] == [0.0, 0.0]
    assert report["diff"]["NDCG@10"]["ci95"][0] < -0.005
    assert report["noninferior_at_10"] is False


def test_verdict_uses_the_lower_bound_in_points() -> None:
    # 10 rows won and 10 lost: mean difference 0, lower bounds near -4.5 points
    c, r = sides(set(range(10)), set(range(10, 20)))
    report = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS, margin_pt=0.5)
    assert report["diff"]["HR@10"]["mean"] == 0.0 and report["diff"]["NDCG@10"]["mean"] == 0.0
    assert report["diff"]["HR@10"]["ci95"][0] < -0.02 < 0.02 < report["diff"]["HR@10"]["ci95"][1]
    assert report["noninferior_at_10"] is False
    narrow = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS, margin_pt=2.0)
    assert narrow["noninferior_at_10"] is False
    wide = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS, margin_pt=10.0)
    assert wide["noninferior_at_10"] is True


def test_verdict_fails_on_hr_alone() -> None:
    # reference hits 100 rows at rank 9, candidate 50 other rows at rank 0: HR@10 -25, NDCG@10 up
    c = [cand(i, t, beams(t, 0 if 100 <= i < 150 else None)) for i, t in enumerate(TARGETS)]
    r = [ref(t, beams(t, 9 if i < 100 else None)) for i, t in enumerate(TARGETS)]
    report = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS, margin_pt=0.5)
    assert report["diff"]["HR@10"]["mean"] == pytest.approx(-0.25)
    assert report["diff"]["NDCG@10"]["ci95"][0] > 0
    assert report["noninferior_at_10"] is False


def test_bootstrap_fills_every_chunk() -> None:
    # 1,000 values: 4,000 resamples per chunk, so 10,000 resamples take three chunks
    assert bootstrap_ci([0.25] * 1000, list(map(str, range(1000)))) == (0.25, 0.25)


def test_subset_run_is_scored_on_its_own_rows_and_rendered_in_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = [ref(t, beams(t, 0 if i == 1 else None)) for i, t in enumerate(TARGETS[:10])]
    subset = [cand(i, TARGETS[i], beams(TARGETS[i], 0 if i in (1, 4) else None)) for i in (1, 4, 7)]
    users = USERS.copy()
    users[7] = users[1]
    pin_users(monkeypatch, users)
    report = compare(subset[::-1], reference, catalog=CATALOG, category=CAT, user_ids=users)
    assert (report["paired_rows"], report["reference_rows"]) == (3, 10)
    assert report["paired_users"] == 2
    assert report["reference"]["HR@1"] == pytest.approx(1 / 3)
    assert report["candidate"]["HR@1"] == pytest.approx(2 / 3)
    text = render_markdown(report)
    assert text.startswith(
        "# MiniOneRec comparison: Office_Products, 3 of 10 reference rows paired"
    )
    assert "| HR@1 | 0.3333 | 0.6667 | +33.33 | [" in text


@pytest.mark.parametrize("cand_rows,ref_rows", [(1, 200), (199, 199), (200, 201)])  # type: ignore[misc]
def test_a_partial_split_gets_metrics_but_no_verdict(cand_rows: int, ref_rows: int) -> None:
    c, r = sides(set(), set())
    report = compare(
        c[:cand_rows], [*r, r[0]][:ref_rows], catalog=CATALOG, category=CAT, user_ids=USERS
    )
    assert (report["paired_rows"], report["reference_rows"]) == (cand_rows, ref_rows)
    assert report["diff"]["HR@10"]["ci95"] == [0.0, 0.0]
    assert report["noninferior_at_10"] is None
    assert render_markdown(report).rstrip().endswith(": not evaluated (partial split)")


def test_refuse_a_paired_row_outside_the_user_mapping() -> None:
    c, r = sides(set(), set())
    shifted = [{**row, "row": row["row"] + 1} for row in c]
    with pytest.raises(ValueError, match="row 200 has no user"):
        compare(shifted, [r[0], *r], catalog=CATALOG, category=CAT, user_ids=USERS)


def test_a_row_of_another_user_with_the_same_target_gets_no_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c, r = sides({0, 1}, {0, 1})
    r[1] = {**r[0], "input": "another history"}
    c[1] = {**c[0], "row": 1}
    monkeypatch.setitem(upstream.TEST_PAIRS_SHA256, CAT, pairs_digest(r))
    assert compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS)["noninferior_at_10"] is True
    for wrong in ([r[0], r[0], *r[2:]], [r[1], r[0], *r[2:]]):  # duplicated, then swapped
        report = compare(c, wrong, catalog=CATALOG, category=CAT, user_ids=USERS)
        assert report["noninferior_at_10"] is None
        assert report["not_evaluated"] == ["rows that differ from the pinned split"]
    # run.py's labels say which row each one is, so no input is needed.
    assert compare(c, c, catalog=CATALOG, category=CAT, user_ids=USERS)["noninferior_at_10"] is True


def test_labeled_row_order() -> None:
    c, r = sides(set(range(5)), {5})
    report = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS)
    assert compare(c[::-1], r, catalog=CATALOG, category=CAT, user_ids=USERS) == report


def test_top10_is_independent_of_tail_length() -> None:
    c, r = sides(set(range(13, 18)), {18})
    full = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS)
    for row in c:
        row["predict"] = row["predict"][:10]
    trimmed = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS)
    assert trimmed["ks"] == [1, 3, 5, 10]
    assert trimmed["diff"].items() <= full["diff"].items()
    assert trimmed["noninferior_at_10"] == full["noninferior_at_10"]


def test_a_labeled_reference_out_of_order_is_refused() -> None:
    same_target = [cand(row, TARGETS[0], filler()) for row in range(2)]
    assert pair_rows(same_target, same_target)
    with pytest.raises(ValueError, match="row 0: the reference has row 1 at this position"):
        pair_rows(same_target, same_target[::-1])


@pytest.mark.parametrize("label", [0.0, False])  # type: ignore[misc]
def test_reject_noninteger_reference_row(label: float | bool) -> None:
    c, r = sides(set(), set())
    r[0]["input"] = "different history"
    assert compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS)["noninferior_at_10"] is None

    for i, row in enumerate(r):
        row["row"] = i
    r[0]["row"] = label
    with pytest.raises(ValueError, match="row"):
        compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS)


@pytest.mark.parametrize("side,name", [(0, "candidate"), (1, "reference")])  # type: ignore[misc]
@pytest.mark.parametrize("bad", [TARGETS[7], None, [TARGETS[7], None]])  # type: ignore[misc]
def test_predict_must_be_a_list_of_strings(side: int, name: str, bad: Any) -> None:
    files = sides({7}, {7})
    files[side][7]["predict"] = bad  # a bare SID string has more than 10 characters
    with pytest.raises(ValueError, match=f"row 7: the {name}'s 'predict' is not a list of strings"):
        compare(*files, catalog=CATALOG, category=CAT, user_ids=USERS)


@pytest.mark.parametrize("side,bad", [(0, float("nan")), (0, float("inf")), (1, float("nan"))])  # type: ignore[misc]
def test_nonfinite_scores_get_metrics_but_no_verdict(side: int, bad: float) -> None:
    files = sides({0}, {0})
    for row in files[side]:
        row["scores"] = [-1.0] * 50
    finite = compare(*files, catalog=CATALOG, category=CAT, user_ids=USERS)
    assert finite["noninferior_at_10"] is True and "not_evaluated" not in finite
    files[side][7]["scores"][49] = bad
    report = compare(*files, catalog=CATALOG, category=CAT, user_ids=USERS)
    assert render_markdown(report).endswith(": not evaluated (NaN or infinite beam scores)\n")
    assert report.pop("noninferior_at_10") is None and report.pop("not_evaluated")
    assert report.items() <= finite.items()


def test_empty_reference_prediction_cannot_turn_a_loss_into_a_pass() -> None:
    c, r = sides(set(), {7})
    catalog = CATALOG | set(filler())
    before = compare(c, r, catalog=catalog, category=CAT, user_ids=USERS)
    assert before["noninferior_at_10"] is False

    r[7]["predict"][0] = ""
    report = compare(c, r, catalog=catalog, category=CAT, user_ids=USERS)
    assert report["reference"]["min_beams"] == 50
    assert report["reference"]["invalid_sids_all"] == 1
    assert report["diff"]["HR@10"]["mean"] == 0.0
    assert report["noninferior_at_10"] is None
    assert report["not_evaluated"] == ["empty SID in reference top 10"]


def test_empty_reference_prediction_uses_cleaned_top_ten_only() -> None:
    c, r = sides(set(), set())
    r[7]["predict"][10] = ""
    assert compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS)["noninferior_at_10"] is True
    r[7]["predict"][9] = '"  "\n'
    report = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS)
    assert report["noninferior_at_10"] is None
    assert render_markdown(report).endswith(": not evaluated (empty SID in reference top 10)\n")


def test_missing_reference_beams_get_metrics_but_no_verdict() -> None:
    c, r = sides(set(), set(range(1, 200)))
    r[1:] = [{**row, "predict": []} for row in r[1:]]
    report = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS)
    assert report["diff"]["HR@10"]["ci95"] == [0.0, 0.0]  # the reference's hits are lost
    assert report["noninferior_at_10"] is None
    assert report["not_evaluated"] == ["a row with fewer than 10 beams"]


def test_invalid_sids_are_counted_per_side_and_inputs_are_cleaned() -> None:
    bad = "<a_9><b_9><c_9>"
    t0, t1 = "<a_0><b_0><c_0>", "<a_1><b_1><c_1>"
    valid = [f"<a_{i}><b_{i}><c_{i}>" for i in range(2, 9)]  # seven catalog SIDs as padding
    c = [cand(0, t0, [f'"{t0}"\n', bad, bad, *valid]), cand(1, t1, [t1, bad, bad, *valid])]
    r = [
        {"input": "p", "output": [f'"{t0}"'], "predict": [t0 + "\n", t1, t0, *valid]},
        ref(t1, [bad, t1, bad, *valid]),
    ]
    report = compare(c, r, catalog={t0, t1, *valid}, category=CAT, user_ids=USERS)
    assert report["candidate"]["invalid_sids_all"] == 4
    assert report["reference"]["invalid_sids_all"] == 2
    assert report["candidate"]["HR@1"] == 1.0 and report["reference"]["HR@1"] == 0.5
    assert report["ks"] == [1, 3, 5, 10]


def test_a_row_with_fewer_beams_than_the_rest_is_visible_in_the_report() -> None:
    c = [cand(0, TARGETS[0], filler()), cand(1, TARGETS[1], filler(12))]
    r = [ref(TARGETS[0], filler()), ref(TARGETS[1], filler())]
    report = compare(c, r, catalog=CATALOG, category=CAT, user_ids=USERS)
    assert report["candidate"]["min_beams"] == 12 and report["reference"]["min_beams"] == 50
    assert "Fewest beams in any row: candidate 12, reference 50." in render_markdown(report)


def test_fewer_than_ten_beams_is_refused() -> None:
    with pytest.raises(ValueError, match="no K=10 common"):
        compare(
            [cand(0, TARGETS[0], [TARGETS[0]] * 5)],
            [ref(TARGETS[0], filler())],
            catalog=CATALOG,
            category=CAT,
            user_ids=USERS,
        )


def test_empty_side_is_refused() -> None:
    with pytest.raises(ValueError, match="the reference file is empty"):
        compare([cand(0, TARGETS[0], filler())], [], catalog=CATALOG, category=CAT, user_ids=USERS)


def test_cli_writes_report_json_and_a_short_ascii_markdown(tmp_path: Path) -> None:
    c, r = sides(set(range(200)), set(range(200)))
    test_csv = upstream.eval_csv_path(tmp_path, CAT)
    test_csv.parent.mkdir(parents=True)
    test_csv.write_text("user_id\n" + "\n".join(USERS) + "\n")
    (tmp_path / "cand.json").write_text(json.dumps(c))
    (tmp_path / "ref.json").write_text(json.dumps(r))
    (tmp_path / "catalog.json").write_text(
        json.dumps([[f"<a_{i}>", f"<b_{i}>", f"<c_{i}>"] for i in range(200)])
    )
    main(
        [
            "--candidate", str(tmp_path / "cand.json"),
            "--reference", str(tmp_path / "ref.json"),
            "--catalog", str(tmp_path / "catalog.json"),
            "--minionerec-dir", str(tmp_path),
            "--category", "Office_Products",
            "--out-dir", str(tmp_path / "out"),
        ]
    )  # fmt: skip
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["category"] == "Office_Products" and report["margin_pt"] == 0.5
    assert report["noninferior_at_10"] is True
    text = (tmp_path / "out" / "report.md").read_text()
    text.encode("ascii")
    assert "| HR@10 | 1.0000 | 1.0000 | +0.00 | [+0.00, +0.00] |" in text
    assert "resamples 200 users" in text
    assert text.rstrip().splitlines()[-1].endswith("yes")
