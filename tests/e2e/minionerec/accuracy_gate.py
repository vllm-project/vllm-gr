# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Checks for the MiniOneRec accuracy gate, apart from the GPU run so they test on a host."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from benchmarks.minionerec.compare import MARGIN_PT
from benchmarks.minionerec.ranking_metrics import (
    clean_prediction,
    clean_target,
    evaluate_rows,
)
from benchmarks.minionerec.run import BEAM_WIDTH

GATED = ("HR@10", "NDCG@10")
REPLAY_OBSERVED = "graphs, replay observed"


def summarize(
    records: Sequence[Mapping[str, Any]],
    prepared: Mapping[str, Any],
    run_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """One run's input identity, output validity, graph evidence and calc.py metrics."""
    metrics = evaluate_rows(
        [[clean_prediction(s) for s in r["predict"]] for r in records],
        [clean_target(r["output"]) for r in records],
    )
    return {
        "category": prepared["category"],
        "rows": len(records),
        "prompts_digest": prepared["digests"]["prompts"],
        "invalid_sids": sum(r["invalid"] for r in records),
        "min_unique_beams": min(r["unique"] for r in records),
        "nonfinite_scores": sum(not math.isfinite(s) for r in records for s in r["scores"]),
        "graph_mode": run_meta["graph_mode"],
        "metrics": {k: v for k, v in metrics.items() if k.startswith(("HR@", "NDCG@"))},
    }


def gate_failures(
    summary: Mapping[str, Any], expected: Mapping[str, Any], *, margin_pt: float = MARGIN_PT
) -> list[str]:
    """Every way ``summary`` misses its baseline entry; an empty list passes.

    Each K=10 metric must reach ``evaluate.py``'s value minus ``margin_pt`` points. Equality
    passes. This compares the averages only, so it is looser than ``compare.py``'s verdict,
    which holds the lower 95% bounds to the same margin.
    """
    failures = [
        f"{key} {summary[key]!r} differs from the baseline {expected[key]!r}"
        for key in ("rows", "prompts_digest")
        if summary[key] != expected[key]
    ]
    if summary["invalid_sids"]:
        failures.append(f"{summary['invalid_sids']} predicted SIDs are not in the catalog")
    if summary["min_unique_beams"] != BEAM_WIDTH:
        failures.append(f"a row has {summary['min_unique_beams']} distinct beams, not {BEAM_WIDTH}")
    if summary["nonfinite_scores"]:
        failures.append(f"{summary['nonfinite_scores']} beam scores are NaN or infinite")
    if summary["graph_mode"] != REPLAY_OBSERVED:
        failures.append(f"graph mode is {summary['graph_mode']!r}, not {REPLAY_OBSERVED!r}")
    for key in GATED:
        if key not in summary["metrics"]:  # calc.py takes its K values from the first row
            failures.append(f"{key} is missing: the first row has fewer than 10 beams")
            continue
        reference = expected["evaluate_py"][key]
        floor = reference - margin_pt / 100
        if (value := summary["metrics"][key]) < floor:
            failures.append(
                f"{key} {value:.4f} is below {floor:.4f} "
                f"(evaluate.py {reference:.4f} minus {margin_pt} points)"
            )
    return failures
