# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Score both sides on items the user has not seen, from the files ``compare.py`` reads.

Neither ``run.py`` nor ``evaluate.py`` removes SIDs that are already in the user's history.
This report counts how many each side recommends, then removes them and scores what is left
with ``compare.py``'s metrics and intervals. Rows whose target is itself in the history are
left out of the scores: with seen SIDs removed, neither side can hit them. There is no
verdict, because its margin was set for the full split. Needs no GPU.

Usage::

    python -m benchmarks.minionerec.unseen --candidate predictions.json \\
        --reference reference.json --minionerec-dir MiniOneRec \\
        --category Office_Products --out-dir out
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from benchmarks.baseline import write_json
from benchmarks.minionerec import upstream
from benchmarks.minionerec.compare import compare, pair_rows, pairs_digest
from benchmarks.minionerec.ranking_metrics import clean_prediction, clean_target

SIDES = ("candidate", "reference")


def seen_shares(beams: Sequence[Sequence[str]], histories: Sequence[Sequence[str]]) -> dict:
    """How much of one side's lists is already in the histories, over every row."""
    seen = [[sid in history for sid in row] for row, history in zip(beams, histories, strict=True)]
    in_top10 = [sum(flags[:10]) for flags in seen]
    return {
        "top1": sum(any(flags[:1]) for flags in seen) / len(seen),
        "top10": sum(in_top10) / (10 * len(seen)),
        "rows_with_seen_in_top10": sum(map(bool, in_top10)) / len(seen),
        "fewest_left": min(len(flags) - sum(flags) for flags in seen),
    }


def unseen_report(
    candidate: list[dict],
    reference: list[dict],
    test_rows: Sequence[upstream.EvalRow],
    *,
    category: str,
) -> dict[str, Any]:
    """Seen shares over all rows, then the metrics of the rows with an unseen target."""
    pairs = pair_rows(candidate, reference)
    # Users can share a target, so without row labels only the split itself shows whose row it is.
    for name, side in zip(SIDES, (candidate, reference), strict=True):
        labelled = all("row" in row for row in side)
        if not labelled and pairs_digest(side) != upstream.TEST_PAIRS_SHA256[category]:
            raise ValueError(f"the {name} has no 'row' labels and differs from the pinned split")
    numbers = sorted(row.get("row", position) for position, row in enumerate(candidate))
    for r, (cand, _) in zip(numbers, pairs, strict=True):
        if r >= len(test_rows):
            raise ValueError(f"row {r}: not in the test CSV ({len(test_rows)} rows)")
        target = clean_target(cand["output"])
        if target != test_rows[r].target:
            raise ValueError(
                f"row {r}: the test CSV has target {test_rows[r].target!r}, the run {target!r}"
            )
    rows = [test_rows[r] for r in numbers]
    histories = [row.history for row in rows]
    returned = [
        [[clean_prediction(s) for s in pair[i]["predict"]] for pair in pairs] for i in (0, 1)
    ]
    removed = [
        [[s for s in beams if s not in row.history] for beams, row in zip(side, rows)]
        for side in returned
    ]
    shares = [seen_shares(side, histories) for side in returned]
    scored = [i for i, row in enumerate(rows) if row.target not in row.history]
    if not scored:
        raise ValueError("every target is already in its history: no row to score")
    # Cut every scored list to the shortest one left, so that each K compares full lists.
    longest = min(len(side[i]) for side in removed for i in scored)

    user_ids = [row.user_id for row in test_rows]

    def score(lists: list[list[list[str]]]) -> dict[str, Any]:
        # compare() indexes both the reference and the pinned user list by original row ID.
        # Keep those positions even when the candidate is a subset or a target was seen.
        candidates = []
        references = reference.copy()
        for i in scored:
            r = numbers[i]
            candidates.append(
                {"row": r, "output": rows[i].target, "predict": lists[0][i][:longest]}
            )
            references[r] = {**reference[r], "predict": lists[1][i][:longest]}
        return compare(candidates, references, catalog=set(), user_ids=user_ids, category=category)

    before, after = score(returned), score(removed)
    report = {
        "category": category,
        "rows": len(rows),
        "unseen_target_rows": len(scored),
        "paired_users": after["paired_users"],
        "bootstrap_unit": after["bootstrap_unit"],
        "ks": after["ks"],
        "diff": after["diff"],
    }
    for side, share in zip(SIDES, shares):
        report[side] = {
            "seen": share,
            "as_returned": {key: before[side][key] for key in after["diff"]},
            "seen_removed": {key: after[side][key] for key in after["diff"]},
        }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    """Two tables, as ASCII Markdown."""
    lines = [
        f"# MiniOneRec, unseen items: {report['category']}, {report['rows']} rows",
        "",
        "How much each side recommends that is already in the user's history (by SID):",
        "",
        "| Side | First item | Top 10 | Rows with one in the top 10 | Fewest beams left |",
        "| --- | --- | --- | --- | --- |",
    ]
    for side in reversed(SIDES):
        seen = report[side]["seen"]
        lines.append(
            f"| {side.capitalize()} | {seen['top1']:.1%} | {seen['top10']:.1%} |"
            f" {seen['rows_with_seen_in_top10']:.1%} | {seen['fewest_left']} |"
        )
    lines += [
        "",
        f"The {report['unseen_target_rows']} rows whose target is not in the history, scored as"
        " returned and with seen SIDs removed. The difference is candidate minus reference with"
        " seen SIDs removed, in percentage points, with its 95% interval:",
        "",
        "| Metric | Reference as returned | Reference | Candidate as returned | Candidate |"
        " Diff (pt) | 95% CI (pt) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, d in report["diff"].items():
        lo, hi = d["ci95"]
        before = {side: report[side]["as_returned"][key] for side in SIDES}
        lines.append(
            f"| {key} | {before['reference']:.4f} | {d['reference']:.4f} |"
            f" {before['candidate']:.4f} | {d['candidate']:.4f} | {d['mean'] * 100:+.2f} |"
            f" [{lo * 100:+.2f}, {hi * 100:+.2f}] |"
        )
    return "\n".join([*lines, ""])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--candidate", type=Path, required=True, help="run.py predictions.json")
    parser.add_argument("--reference", type=Path, required=True, help="evaluate.py result file")
    parser.add_argument("--minionerec-dir", type=Path, required=True)
    parser.add_argument("--category", choices=sorted(upstream.CATEGORIES), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    upstream.check_checkout(args.minionerec_dir)
    report = unseen_report(
        json.loads(args.candidate.read_text(encoding="utf-8")),
        json.loads(args.reference.read_text(encoding="utf-8")),
        upstream.read_test_rows(upstream.eval_csv_path(args.minionerec_dir, args.category)),
        category=args.category,
    )
    write_json(args.out_dir / "unseen.json", report)
    text = render_markdown(report)
    (args.out_dir / "unseen.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
