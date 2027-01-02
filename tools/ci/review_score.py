# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Calculate an advisory V2 score from a reviewer's ratings for one base/head pair."""

import argparse
import json
import string

WEIGHTS = {"scope": 15, "correctness": 35, "validation": 25, "claim_evidence": 20, "simplicity": 5}
RATINGS = [str(n) for n in range(11)] + ["N/A", "unassessed"]
BLOCKER_PRIORITY = ("correctness", "other")


class SingleValue(argparse.Action):
    """Allow repeated options only when their parsed values agree."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        previous = getattr(namespace, self.dest)
        if previous is not None and previous != values:
            parser.error(f"{option_string} cannot be both {previous!r} and {values!r}")
        setattr(namespace, self.dest, values)


def commit_sha(value: str) -> str:
    if len(value) != 40 or any(c not in string.hexdigits for c in value):
        raise argparse.ArgumentTypeError("expected a full commit SHA")
    return value.lower()


def comment_citation(value: str) -> str:
    fields = value.split(maxsplit=1)
    if len(fields) == 2:
        path, _, line = fields[0].rpartition(":")
        if path and line.isdecimal() and int(line) > 0:
            return value.strip()
    raise argparse.ArgumentTypeError("cite a changed line and explain redundancy: path:line reason")


def calculate(args: argparse.Namespace) -> dict[str, object]:
    """Apply GR evidence rules before computing the V2 weighted mean."""
    ratings: dict[str, int | str] = {}
    reasons = []
    if args.stale:
        reasons.append("stale snapshot")
    if args.incomplete_diff:
        reasons.append("incomplete diff")

    for key in WEIGHTS:
        value = getattr(args, key)
        ratings[key] = int(value) if value.isdecimal() else value

    evidence = ratings["claim_evidence"]
    if args.unverified_claims:
        if not isinstance(evidence, int):
            raise ValueError("--unverified-claims requires a numeric --claim-evidence rating")
        ratings["claim_evidence"] = min(evidence, 7)
        if args.unverified_claims == "all":
            reasons.append("no claim verified")
    elif evidence in ("missing", "wrong-run"):
        ratings["claim_evidence"] = 0
    elif evidence == "inaccessible":
        ratings["claim_evidence"] = "unassessed"

    blockers = [kind for kind in BLOCKER_PRIORITY if kind in (args.blocker or ())]
    if "correctness" in blockers:
        ratings["correctness"] = 0

    weight = points = pending = 0
    for key, size in WEIGHTS.items():
        rating = ratings[key]
        if rating == "N/A":
            continue
        weight += size
        if isinstance(rating, int):
            points += size * rating
        else:
            pending += size
            reasons.append(f"{key} unassessed")
    if weight == 0:
        reasons.append("no applicable dimensions")

    simplicity = ratings["simplicity"]

    def total(raw: int, simple: int | str) -> tuple[int, int]:
        # Round the weighted mean times ten once, with exact halves rounded up.
        rounded = (20 * raw + weight) // (2 * weight) if weight else 0
        penalize = bool(args.redundant_comment) and isinstance(simple, int) and simple > 0
        penalty = int(penalize and rounded > 0)
        return rounded - penalty, penalty

    score, penalty = total(points, simplicity)
    upper, _ = total(points + 10 * pending, 10 if simplicity == "unassessed" else simplicity)
    if blockers:
        advice = "resolve P0/P1"
    elif ratings["claim_evidence"] == 0 and not args.unverified_claims:
        advice = "supply matching evidence or revise the claim"
    elif reasons or args.unverified_claims:
        advice = "verify outstanding evidence"
    elif score < 80:
        advice = "address review gaps"
    else:
        advice = "request review"

    return {
        "score_version": 2,
        "base_sha": args.base,
        "reviewed_head_sha": args.head,
        "ratings": ratings,
        "claim_evidence_input": evidence,
        "unverified_claims": args.unverified_claims,
        "blocker": blockers[0] if blockers else None,
        "blockers": blockers,
        "redundant_comment": args.redundant_comment,
        "applicable_weight": weight,
        "comment_penalty": penalty,
        "total": score,
        "upper_bound": upper,
        "provisional": bool(reasons),
        "reasons": reasons,
        "advice": advice,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--base", required=True, type=commit_sha, action=SingleValue)
    parser.add_argument("--head", required=True, type=commit_sha, action=SingleValue)
    for key in WEIGHTS:
        choices = RATINGS
        if key == "claim_evidence":
            choices = RATINGS + ["missing", "wrong-run", "inaccessible"]
        parser.add_argument(
            "--" + key.replace("_", "-"), required=True, choices=choices, action=SingleValue
        )
    parser.add_argument(
        "--unverified-claims",
        action=SingleValue,
        choices=["some", "all"],
        help="Requires a numeric --claim-evidence rating. Cap credit at 7",
    )
    parser.add_argument(
        "--blocker",
        action="append",
        choices=BLOCKER_PRIORITY,
        help="Unresolved P0/P1. Repeat for multiple blocker types",
    )
    parser.add_argument(
        "--redundant-comment",
        type=comment_citation,
        action=SingleValue,
        metavar="CITATION",
        help="path:line reason",
    )
    parser.add_argument("--stale", action="store_true", help="The reviewed snapshot has changed")
    parser.add_argument("--incomplete-diff", action="store_true", help="Material changes unread")
    args = parser.parse_args(argv)
    try:
        result = calculate(args)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
