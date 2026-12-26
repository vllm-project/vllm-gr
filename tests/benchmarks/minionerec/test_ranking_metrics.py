# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import math

import pytest

from benchmarks.minionerec.ranking_metrics import (
    TOPK,
    clean_prediction,
    clean_target,
    evaluate_rows,
    first_hit,
    row_scores,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

T0, T1, T2, T3 = (f"<a_{i}><b_{i}><c_{i}>" for i in range(4))


def fill(n: int, tag: str = "x") -> list[str]:
    """n distinct strings that match no target."""
    return [f"<{tag}_{i}><{tag}_{i}><{tag}_{i}>" for i in range(n)]


def test_hand_computed_metrics() -> None:
    # hit ranks (0-based): row0 0, row1 2, row2 9, row3 none
    preds = [
        [T0] + fill(49),
        fill(2) + [T1] + fill(47, "y"),
        fill(9) + [T2] + fill(40, "z"),
        fill(50, "w"),
    ]
    m = evaluate_rows(preds, [T0, T1, T2, T3])
    assert m["HR@1"] == 0.25 and m["HR@3"] == 0.5 and m["HR@5"] == 0.5 and m["HR@10"] == 0.75
    assert m["HR@20"] == 0.75 and m["HR@50"] == 0.75
    assert m["NDCG@1"] == pytest.approx(0.25)
    assert m["NDCG@3"] == pytest.approx((1 + 1 / math.log2(4)) / 4)  # (1 + 0.5) / 4
    assert m["NDCG@5"] == pytest.approx(0.375)
    assert m["NDCG@10"] == pytest.approx((1 + 1 / math.log2(4) + 1 / math.log2(11)) / 4)
    assert (m["rows"], m["n_beam"], m["min_beams"], m["max_beams"]) == (4, 50, 50, 50)
    assert m["not_in_catalog"] is None


def test_row_scores_and_first_hit() -> None:
    assert first_hit([T1, T0, T0], T0) == 1
    assert first_hit([T1], T0) is None
    s = row_scores([T1, T2, T0], T0, [1, 3])  # rank 2
    assert s == {"HR@1": 0.0, "NDCG@1": 0.0, "HR@3": 1.0, "NDCG@3": pytest.approx(0.5)}
    assert row_scores([T1], T0, [1]) == {"HR@1": 0.0, "NDCG@1": 0.0}


def test_targets_in_both_calc_formats() -> None:
    assert clean_target(['"<a_1><b_2><c_3>"']) == "<a_1><b_2><c_3>"
    assert clean_target("<a_1><b_2><c_3>\n") == "<a_1><b_2><c_3>"
    assert clean_target(' "<a_1><b_2><c_3>"\n') == "<a_1><b_2><c_3>"
    # list branch strips quotes, then spaces, in that order and nothing else (as calc.py)
    assert clean_target([' "<a_1>"']) == '"<a_1>'
    assert clean_target(['"<a_1>" ']) == '<a_1>"'
    assert clean_target(['"<a_1>"\n']) == '<a_1>"\n'
    assert clean_prediction('"<a_1><b_2><c_3>"\n') == "<a_1><b_2><c_3>"
    assert clean_prediction('\n"  <a_1>  "') == "<a_1>"


def test_not_in_catalog_counts_only_up_to_the_hit() -> None:
    catalog = {T0, T1, T2}
    bad = "<q_9><q_9><q_9>"
    # invalid at rank 0 and rank 3, hit at rank 1 -> only rank 0 counted
    assert evaluate_rows([[bad, T0, T1, bad]], [T0], catalog)["not_in_catalog"] == 1
    # no hit: every invalid prediction counts
    assert evaluate_rows([[bad, T1, bad, bad]], [T0], catalog)["not_in_catalog"] == 3
    # a hit that is itself outside the catalog is counted (catalog check comes first)
    assert evaluate_rows([[bad, T1, T3, bad]], [T3], catalog)["not_in_catalog"] == 2
    # counted across rows
    m = evaluate_rows([[bad, T0], [T1, bad, T2]], [T0, T2], catalog)
    assert m["not_in_catalog"] == 2


def test_short_rows_drop_large_k_like_calc() -> None:
    m = evaluate_rows([[T1, T0, T2, T3, T1], [T0]], [T0, T0])
    assert m["n_beam"] == 5 and m["min_beams"] == 1 and m["max_beams"] == 5
    assert "HR@10" not in m and "NDCG@10" not in m
    assert [k for k in TOPK if f"HR@{k}" in m] == [1, 3, 5]
    # row0 hits at rank 1, row1 at rank 0; the short row just cannot hit beyond its length
    assert m["HR@1"] == 0.5 and m["HR@3"] == 1.0
    assert m["NDCG@1"] == pytest.approx(0.5)
    assert m["NDCG@3"] == pytest.approx((1 / math.log2(3) + 1) / 2)


def test_n_beam_comes_from_the_first_row() -> None:
    m = evaluate_rows([[T1], [T0, T1, T2, T3, T1]], [T0, T0])
    assert m["n_beam"] == 1 and "HR@3" not in m
    assert m["HR@1"] == 0.5


def test_rejects_misaligned_or_empty_input() -> None:
    with pytest.raises(ValueError, match="2 prediction rows but 1 targets"):
        evaluate_rows([[T0], [T1]], [T0])
    with pytest.raises(ValueError, match="no rows"):
        evaluate_rows([], [])
