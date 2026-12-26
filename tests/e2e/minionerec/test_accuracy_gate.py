# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""The MiniOneRec accuracy gate fails on every miss and passes at its floor."""

import math
from typing import Any

import pytest

from benchmarks.minionerec import upstream
from tests.e2e.minionerec.accuracy_gate import REPLAY_OBSERVED, gate_failures, summarize
from tests.helpers.baseline import get_baseline_path, read_baseline

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

EXPECTED = {
    "rows": 2,
    "prompts_digest": "sha256:p",
    "evaluate_py": {"HR@10": 0.5, "NDCG@10": 0.25},
}


def passing(**changes: Any) -> dict[str, Any]:
    summary = {
        "rows": 2,
        "prompts_digest": "sha256:p",
        "invalid_sids": 0,
        "min_unique_beams": 50,
        "nonfinite_scores": 0,
        "graph_mode": REPLAY_OBSERVED,
        "metrics": {"HR@10": 0.495, "NDCG@10": 0.245},
    }
    return summary | changes


def summary_with_last_score(last: float) -> dict[str, Any]:
    """Two rows, a hit at rank 1 and a miss; ``last`` is the miss's 50th beam score."""
    filler = [f"<x_{i}><x_{i}><x_{i}>" for i in range(50)]
    valid: dict[str, Any] = {"invalid": 0, "unique": 50}
    hit = ["<a_1><b_1><c_1>", *filler[1:]]
    records = [
        {"output": "<a_1><b_1><c_1>\n", "predict": hit, "scores": [-1.0] * 50, **valid},
        {"output": "<a_2><b_2><c_2>\n", "predict": filler, "scores": [-1.0] * 49 + [last], **valid},
    ]
    return summarize(
        records,
        {"category": "Office_Products", "digests": {"prompts": "sha256:p"}},
        {"graph_mode": REPLAY_OBSERVED},
    )


def test_summarize_scores_records_as_calc_py() -> None:
    summary = summary_with_last_score(-1.0)
    assert summary["rows"] == 2 and summary["prompts_digest"] == "sha256:p"
    assert summary["metrics"]["HR@1"] == summary["metrics"]["HR@10"] == 0.5
    assert summary["metrics"]["NDCG@10"] == 0.5
    assert gate_failures(summary, EXPECTED) == []


@pytest.mark.parametrize("last", [math.nan, math.inf, -math.inf])  # type: ignore[misc]
def test_one_non_finite_score_below_the_top_10_fails(last: float) -> None:
    summary = summary_with_last_score(last)
    assert gate_failures(summary, EXPECTED) == ["1 beam scores are NaN or infinite"]


def test_short_first_row_reports_every_failure() -> None:
    def row(n: int) -> dict[str, Any]:
        filler = [str(i) for i in range(n)]
        return {"output": "0", "predict": filler, "scores": [-1.0] * n, "unique": n, "invalid": 0}

    summary = summarize(
        [row(9), row(50)],
        {"category": "Office_Products", "digests": {"prompts": "sha256:p"}},
        {"graph_mode": REPLAY_OBSERVED},
    )
    assert gate_failures(summary, EXPECTED) == [
        "a row has 9 distinct beams, not 50",
        "HR@10 is missing: the first row has fewer than 10 beams",
        "NDCG@10 is missing: the first row has fewer than 10 beams",
    ]


def test_a_run_at_the_floor_passes() -> None:
    assert gate_failures(passing(), EXPECTED, margin_pt=0.5) == []


@pytest.mark.parametrize(  # type: ignore[misc]
    "changes,reason",
    [
        ({"metrics": {"HR@10": 0.4949, "NDCG@10": 0.25}}, "HR@10 0.4949 is below 0.4950"),
        ({"metrics": {"HR@10": 0.5, "NDCG@10": 0.2449}}, "NDCG@10 0.2449 is below 0.2450"),
        ({"rows": 1}, "rows 1 differs"),
        ({"prompts_digest": "sha256:q"}, "prompts_digest 'sha256:q' differs"),
        ({"invalid_sids": 3}, "3 predicted SIDs are not in the catalog"),
        ({"min_unique_beams": 49}, "49 distinct beams"),
        ({"graph_mode": "graphs enabled, replay not observed"}, "replay not observed"),
    ],
)
def test_each_miss_fails_with_its_reason(changes: dict[str, Any], reason: str) -> None:
    (failure,) = gate_failures(passing(**changes), EXPECTED, margin_pt=0.5)
    assert reason in failure


def test_the_baseline_covers_every_category_at_k10() -> None:
    baseline = read_baseline(get_baseline_path("minionerec_accuracy.json"))
    assert baseline["inputs"] == {
        "minionerec_commit": upstream.MINIONEREC_COMMIT,
        "hf_repo": upstream.HF_REPO,
        "hf_revision": upstream.HF_REVISION,
    }
    assert set(baseline["categories"]) == set(upstream.CATEGORIES)
    assert set(baseline["source"]["reference_sha256"]) == set(upstream.CATEGORIES)
    for category, entry in baseline["categories"].items():
        assert set(entry["evaluate_py"]) == {"HR@10", "NDCG@10"}
        assert entry["rows"] == upstream.TEST_ROWS[category]
