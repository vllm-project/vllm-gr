# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare a vLLM-GR run with MiniOneRec's ``evaluate.py`` output on the same rows.

The candidate is ``run.py``'s ``predictions.json`` (rows carry ``row``); the reference is
``evaluate.py``'s result file (indexed by position). Rows are paired, refused when a target
differs or ``predict`` is not a list of strings, and scored with ``ranking_metrics``. The
report gives each side's metrics and paired differences (candidate minus reference) with
95% bootstrap intervals resampled by user. The verdict, ``noninferior_at_10``, is true when
the lower bounds of both the HR@10 and the NDCG@10 difference are above ``-margin``.
It is null, with the reasons in ``not_evaluated``, when the files cannot
support a verdict: a partial split, a file without ``row`` labels whose rows differ from the
pinned split, a row with fewer than 10 beams, an empty SID in the reference top 10, or a
non-finite beam score. Scores are optional. If no row on one side reaches 10 beams, there is no
K=10 to compare: that is an error, and no report is written.

Usage::

    python -m benchmarks.minionerec.compare --candidate predictions.json \\
        --reference reference.json --catalog catalog.json \\
        --minionerec-dir MiniOneRec --category Office_Products --out-dir out
"""

import argparse
import csv
import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.baseline import write_json
from benchmarks.minionerec import upstream
from benchmarks.minionerec.ranking_metrics import (
    TOPK,
    clean_prediction,
    clean_target,
    evaluate_rows,
    row_scores,
)

BOOTSTRAP_RESAMPLES = 10_000
# The margin was never changed after a run; the README's "Verdict" section gives the reasons.
MARGIN_PT = 0.5


def pair_rows(candidate: list[dict], reference: list[dict]) -> list[tuple[dict, dict]]:
    """Pair each candidate row with its reference row, in row order, refusing any mismatch."""
    for name, entries in (("candidate", candidate), ("reference", reference)):
        labelled = ["row" in entry for entry in entries]
        if any(labelled) and not all(labelled):
            raise ValueError(
                f"{name} entry {labelled.index(False)}: no 'row' key, but other entries have one;"
                " rows are paired by 'row' or all by position, not a mix"
            )
    if reference and "row" in reference[0]:
        for i, ref in enumerate(reference):
            if type(ref["row"]) is not int or ref["row"] != i:
                raise ValueError(f"row {i}: the reference has row {ref['row']!r} at this position")
    pairs: dict[int, tuple[dict, dict]] = {}
    for position, cand in enumerate(candidate):
        r = cand.get("row", position)
        if type(r) is not int:
            raise ValueError(f"row {r!r} (entry {position}): the row label is not an integer")
        if r < 0:
            raise ValueError(f"row {r} (entry {position}): negative row label")
        if r in pairs:
            raise ValueError(f"row {r} (entry {position}): duplicate row label")
        if r >= len(reference):
            raise ValueError(f"row {r}: not in the reference ({len(reference)} rows)")
        ref = reference[r]
        for side, record in (("candidate", cand), ("reference", ref)):
            beams = record.get("predict")
            # A bare SID string would count each of its characters as a beam.
            if not isinstance(beams, list) or not all(isinstance(s, str) for s in beams):
                raise ValueError(f"row {r}: the {side}'s 'predict' is not a list of strings")
        cand_target, ref_target = clean_target(cand["output"]), clean_target(ref["output"])
        if cand_target != ref_target:
            raise ValueError(
                f"row {r}: targets differ (candidate {cand_target!r}, reference {ref_target!r});"
                " the files are not from the same split or are out of step"
            )
        pairs[r] = (cand, ref)
    return [pairs[r] for r in sorted(pairs)]


def pairs_digest(rows: Sequence[dict]) -> str:
    """SHA-256 of the rows' (``input``, target) pairs, in order."""
    pairs = [[row.get("input"), clean_target(row["output"])] for row in rows]
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


def bootstrap_ci(
    diffs: Sequence[float],
    user_ids: Sequence[str],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> tuple[float, float]:
    """Resample whole users with replacement, keeping the mean weighted by interactions."""
    # Number users in first-row order so a given seed always selects the same histories.
    index = {uid: i for i, uid in enumerate(dict.fromkeys(user_ids))}
    n = len(index)
    if n == 0:
        raise ValueError("no values to resample")
    groups = [index[uid] for uid in user_ids]
    sizes = np.bincount(groups)
    totals = np.bincount(groups, weights=diffs)
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    chunk = max(1, 4_000_000 // n)
    for start in range(0, resamples, chunk):
        stop = min(start + chunk, resamples)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = totals[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def compare(
    candidate: list[dict],
    reference: list[dict],
    *,
    catalog: set[str],
    user_ids: Sequence[str],
    margin_pt: float = MARGIN_PT,
    category: str,
) -> dict[str, Any]:
    """Metrics for both sides, paired differences and the K=10 verdict."""
    for name, side_rows in (("candidate", candidate), ("reference", reference)):
        if not side_rows:
            raise ValueError(f"the {name} file is empty")
    pairs = pair_rows(candidate, reference)
    users_digest = hashlib.sha256(json.dumps(user_ids).encode()).hexdigest()
    if users_digest != upstream.TEST_USERS_SHA256[category]:
        raise ValueError(f"user IDs do not match the pinned {category} test split")
    # pair_rows validates the labels and sorts by row ID. A subset can skip rows.
    row_ids = [c.get("row", i) for i, (c, _) in enumerate(pairs)]
    if row_ids[-1] >= len(user_ids):
        raise ValueError(f"row {row_ids[-1]} has no user in the pinned {category} test split")
    users = [user_ids[i] for i in row_ids]
    targets = [clean_target(c["output"]) for c, _ in pairs]
    lists = {
        "candidate": [[clean_prediction(s) for s in c["predict"]] for c, _ in pairs],
        "reference": [[clean_prediction(s) for s in r["predict"]] for _, r in pairs],
    }
    stats = {side: evaluate_rows(p, targets, catalog) for side, p in lists.items()}
    # Score the K values both sides can reach; a shorter row cannot hit beyond its length.
    longest = min(s["max_beams"] for s in stats.values())
    ks = [k for k in TOPK if k <= longest]
    if 10 not in ks:
        raise ValueError(f"no K=10 common to both sides (most beams in any row: {longest})")
    rows = {side: [row_scores(p, t, ks) for p, t in zip(ps, targets)] for side, ps in lists.items()}
    report: dict[str, Any] = {
        "category": category,
        "candidate_rows": len(candidate),
        "reference_rows": len(reference),
        "paired_rows": len(pairs),
        "paired_users": len(set(users)),
        "bootstrap_unit": "user",
        "ks": ks,
        "margin_pt": margin_pt,
    }
    for side, ps in lists.items():
        report[side] = {
            "rows": stats[side]["rows"],
            "invalid_sids_all": sum(s not in catalog for p in ps for s in p),
            "min_beams": stats[side]["min_beams"],
            "cc_not_in_catalog": stats[side]["not_in_catalog"],
            # sum() of the per-row scores, the same arithmetic as the paired differences below
            **{key: sum(row[key] for row in rows[side]) / len(pairs) for key in rows[side][0]},
        }
    diff: dict[str, Any] = {}
    # One seed per metric, by its place in the full TOPK order: the report numbers depend on it,
    # and a K that the lists are too short for must not shift the seeds of the others.
    for seed, key in enumerate(f"{name}@{k}" for name in ("HR", "NDCG") for k in TOPK):
        if key not in report["candidate"]:
            continue
        d = [c[key] - r[key] for c, r in zip(rows["candidate"], rows["reference"])]
        diff[key] = {
            "candidate": report["candidate"][key],
            "reference": report["reference"][key],
            "mean": sum(d) / len(d),
            "ci95": list(bootstrap_ci(d, users, seed=seed)),
        }
    margin = margin_pt / 100.0
    report["diff"] = diff
    noninferior = all(diff[k]["ci95"][0] > -margin for k in ("HR@10", "NDCG@10"))
    # Few rows can agree by chance: one row that both sides miss has the interval [0, 0].
    # pair_rows refuses repeated and out-of-range rows, so equal counts leave no row out.
    full_split = len(pairs) == len(reference) == upstream.TEST_ROWS[category]
    # Users can share a target, so a row's position and target do not show whose row it is.
    # run.py's row label does; a file without labels must hold the pinned split, in order.
    known_rows = all(
        all("row" in row for row in side)
        or pairs_digest(side) == upstream.TEST_PAIRS_SHA256[category]
        for side in (candidate, reference)
    )
    scores = (s for row in (*candidate, *reference) for s in row.get("scores") or ())
    problems = {
        "partial split": not full_split,
        "rows that differ from the pinned split": full_split and not known_rows,
        "a row with fewer than 10 beams": min(s["min_beams"] for s in stats.values()) < 10,
        "empty SID in reference top 10": any("" in beams[:10] for beams in lists["reference"]),
        "NaN or infinite beam scores": not all(map(math.isfinite, scores)),
    }
    reasons = [reason for reason, found in problems.items() if found]
    report["noninferior_at_10"] = None if reasons else noninferior
    if reasons:
        report["not_evaluated"] = reasons
    return report


def render_markdown(report: dict[str, Any]) -> str:
    """One table and the verdict line, as ASCII Markdown."""
    c, r = report["candidate"], report["reference"]
    lines = [
        f"# MiniOneRec comparison: {report['category']},"
        f" {report['paired_rows']} of {report['reference_rows']} reference rows paired",
        "",
        "Differences are in percentage points, candidate minus reference. The 95% percentile"
        f" bootstrap resamples {report['paired_users']:,} users with replacement"
        f" ({BOOTSTRAP_RESAMPLES:,} draws), averaging paired differences over all interactions"
        " in each draw. Invalid SIDs over all"
        f" beams: candidate {c['invalid_sids_all']}, reference {r['invalid_sids_all']}."
        f" Fewest beams in any row: candidate {c['min_beams']}, reference {r['min_beams']}.",
        "",
        "| Metric | Reference | Candidate | Diff (pt) | 95% CI (pt) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, d in report["diff"].items():
        lo, hi = d["ci95"]
        lines.append(
            f"| {key} | {d['reference']:.4f} | {d['candidate']:.4f} | {d['mean'] * 100:+.2f} |"
            f" [{lo * 100:+.2f}, {hi * 100:+.2f}] |"
        )
    verdict = "yes" if report["noninferior_at_10"] else "not shown"
    if "not_evaluated" in report:
        verdict = f"not evaluated ({', '.join(report['not_evaluated'])})"
    margin = report["margin_pt"]
    lines += [
        "",
        f"No worse than the reference at K=10 by more than {margin} points (lower 95% bounds"
        f" of the HR@10 and NDCG@10 differences both above -{margin}): {verdict}",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--candidate", type=Path, required=True, help="run.py predictions.json")
    parser.add_argument("--reference", type=Path, required=True, help="evaluate.py result file")
    parser.add_argument("--catalog", type=Path, required=True, help="catalog.json")
    parser.add_argument("--minionerec-dir", type=Path, required=True, help="MiniOneRec checkout")
    parser.add_argument("--category", choices=sorted(upstream.CATEGORIES), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    catalog = {"".join(t) for t in json.loads(args.catalog.read_text(encoding="utf-8"))}
    test_csv = upstream.eval_csv_path(args.minionerec_dir, args.category)
    with test_csv.open(encoding="utf-8", newline="") as f:
        user_ids = [row["user_id"] for row in csv.DictReader(f)]
    report = compare(
        json.loads(args.candidate.read_text(encoding="utf-8")),
        json.loads(args.reference.read_text(encoding="utf-8")),
        catalog=catalog,
        user_ids=user_ids,
        category=args.category,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "report.json", report)
    text = render_markdown(report)
    (args.out_dir / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
