# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise advisory review scoring without checking out or running the candidate."""

import json
from typing import Any

import pytest

from tools.ci.review_score import main

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

BASE = "a" * 40
HEAD = "b" * 40


def score(capsys: pytest.CaptureFixture[str], *flags: str, **changes: str) -> dict[str, Any]:
    inputs = dict(
        base=BASE,
        head=HEAD,
        scope="10",
        correctness="10",
        validation="10",
        claim_evidence="10",
        simplicity="10",
    )
    inputs.update(changes)
    argv = [part for key, value in inputs.items() for part in ("--" + key.replace("_", "-"), value)]
    main([*argv, *flags])
    result: dict[str, Any] = json.loads(capsys.readouterr().out)
    return result


@pytest.mark.parametrize(  # type: ignore[misc]
    "validation,evidence,total,weight,upper",
    [
        ("8", "missing", 75, 100, 75),  # GR #1169, same head before and after raw records
        ("8", "8", 91, 100, 91),
        ("7", "missing", 73, 100, 73),  # #1316 rounds 72.5 up
        ("10", "inaccessible", 80, 100, 100),  # #1266
        ("unassessed", "N/A", 69, 80, 100),  # #1183
        ("10", "N/A", 100, 80, 100),  # #1209
    ],
)
def test_published_scores(
    capsys: pytest.CaptureFixture[str],
    validation: str,
    evidence: str,
    total: int,
    weight: int,
    upper: int,
) -> None:
    result = score(capsys, validation=validation, claim_evidence=evidence)
    assert result["score_version"] == 2
    assert (result["base_sha"], result["reviewed_head_sha"]) == (BASE, HEAD)
    assert (result["total"], result["applicable_weight"]) == (total, weight)
    assert result["upper_bound"] == upper
    assert result["provisional"] == (total != upper)


@pytest.mark.parametrize("evidence", ["missing", "wrong-run"])  # type: ignore[misc]
def test_same_total_different_actions(capsys: pytest.CaptureFixture[str], evidence: str) -> None:
    supported = score(capsys, scope="5", validation="5")
    missing = score(capsys, claim_evidence=evidence)
    waiting = score(capsys, claim_evidence="inaccessible")
    assert supported["total"] == missing["total"] == waiting["total"] == 80
    assert supported["advice"] == "request review"
    assert supported["blocker"] is None and supported["blockers"] == []
    assert supported["unverified_claims"] is None
    assert missing["ratings"]["claim_evidence"] == 0
    assert not missing["provisional"]
    assert missing["advice"] == "supply matching evidence or revise the claim"
    assert waiting["ratings"]["claim_evidence"] == "unassessed"
    assert waiting["advice"].startswith("verify")


def test_unverified_claims(capsys: pytest.CaptureFixture[str]) -> None:
    some = score(capsys, "--unverified-claims", "some")
    assert some["unverified_claims"] == "some"
    assert some["ratings"]["claim_evidence"] == 7
    assert some["total"] == 94 and not some["provisional"]
    assert some["advice"] != "request review"
    none = score(capsys, "--unverified-claims", "all", claim_evidence="3")
    assert none["total"] == 86 and none["provisional"]


@pytest.mark.parametrize("status", ["some", "all"])  # type: ignore[misc]
def test_zero_credit_pending_verification(capsys: pytest.CaptureFixture[str], status: str) -> None:
    result = score(capsys, "--unverified-claims", status, claim_evidence="0")
    assert result["total"] == 80
    assert result["provisional"] == (status == "all")
    assert result["advice"] == "verify outstanding evidence"


@pytest.mark.parametrize(  # type: ignore[misc]
    "key,first,second",
    [
        ("base", BASE, HEAD),
        ("head", HEAD, BASE),
        ("scope", "8", "10"),
        ("correctness", "0", "10"),
        ("validation", "unassessed", "10"),
        ("claim_evidence", "missing", "10"),
        ("claim_evidence", "10", "missing"),
        ("simplicity", "10", "N/A"),
        ("unverified_claims", "some", "all"),
        ("unverified_claims", "all", "some"),
        ("redundant_comment", "a.py:1 repeats the name", "b.py:2 repeats the assignment"),
    ],
)
def test_conflicting_values(
    capsys: pytest.CaptureFixture[str], key: str, first: str, second: str
) -> None:
    option = "--" + key.replace("_", "-")
    with pytest.raises(SystemExit) as exc:
        score(capsys, f"{option}={second}", **{key: first})
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert f"{option} cannot be both" in output.err


@pytest.mark.parametrize("status", ["some", "all"])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "evidence", ["missing", "wrong-run", "inaccessible", "unassessed", "N/A"]
)
def test_unverified_claims_require_numeric_evidence(
    capsys: pytest.CaptureFixture[str], evidence: str, status: str
) -> None:
    with pytest.raises(SystemExit) as exc:
        score(capsys, "--unverified-claims", status, claim_evidence=evidence)
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "--unverified-claims requires a numeric --claim-evidence" in output.err


def test_blockers_are_independent_of_total(capsys: pytest.CaptureFixture[str]) -> None:
    defect = score(capsys, "--blocker", "correctness")
    other = score(capsys, "--blocker", "other")
    assert defect["ratings"]["correctness"] == 0 and defect["total"] == 65
    assert other["total"] == 100
    assert defect["advice"] == other["advice"] == "resolve P0/P1"


def test_blocker_order_does_not_change_score(capsys: pytest.CaptureFixture[str]) -> None:
    result = score(capsys, "--blocker", "correctness", "--blocker", "other")
    assert result == score(capsys, "--blocker", "other", "--blocker", "correctness")
    assert result["ratings"]["correctness"] == 0
    assert result["total"] == result["upper_bound"] == 65
    assert result["advice"] == "resolve P0/P1"
    assert result["blocker"] == "correctness"
    assert result["blockers"] == ["correctness", "other"]


def test_repeated_identical_flags_are_idempotent(capsys: pytest.CaptureFixture[str]) -> None:
    flags = ("--blocker", "other", "--unverified-claims", "all")
    single = score(capsys, *flags)
    assert score(capsys, *flags, *flags, "--base", BASE.upper(), "--claim-evidence=10") == single
    assert single["blocker"] == "other" and single["blockers"] == ["other"]
    assert single["unverified_claims"] == "all" and single["provisional"]
    assert single["advice"] == "resolve P0/P1"


def test_comment_deduction(capsys: pytest.CaptureFixture[str]) -> None:
    flag = ("--redundant-comment", "worker.py:25 repeats the assignment")
    result = score(capsys, *flag, validation="7")
    assert result["comment_penalty"] == 1 and result["total"] == 92
    for value in ("0", "N/A", "unassessed"):
        assert score(capsys, *flag, simplicity=value)["comment_penalty"] == 0
    pending = score(capsys, *flag, simplicity="unassessed")
    assert (pending["total"], pending["upper_bound"]) == (95, 99)


@pytest.mark.parametrize("gap", ["--stale", "--incomplete-diff"])  # type: ignore[misc]
def test_provisional_even_at_full_points(capsys: pytest.CaptureFixture[str], gap: str) -> None:
    result = score(capsys, gap)
    assert result["total"] == 100 and result["provisional"] and result["reasons"]
    assert result["advice"] != "request review"


def test_no_applicable_weights(capsys: pytest.CaptureFixture[str]) -> None:
    result = score(
        capsys,
        scope="N/A",
        correctness="N/A",
        validation="N/A",
        claim_evidence="N/A",
        simplicity="N/A",
    )
    assert result["total"] == result["applicable_weight"] == 0
    assert result["provisional"] and result["reasons"]


@pytest.mark.parametrize(  # type: ignore[misc]
    "bad",
    [
        {"scope": "11"},
        {"validation": "0.5"},
        {"head": "main"},
        {"redundant_comment": "   "},
        {"redundant_comment": "worker.py:25"},
        {"redundant_comment": "worker.py:0 repeats the assignment"},
    ],
)
def test_invalid_inputs(capsys: pytest.CaptureFixture[str], bad: dict[str, str]) -> None:
    with pytest.raises(SystemExit) as exc:
        score(capsys, **bad)
    assert exc.value.code == 2
    assert not capsys.readouterr().out
