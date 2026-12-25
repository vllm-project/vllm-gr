# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Adapted from https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/calc.py

"""MiniOneRec ranking metrics, ported from its ``calc.py``.

Standard library only. The same arithmetic as ``calc.py`` as importable functions, plus
per-row scores. Callers clean strings first with ``clean_prediction`` and ``clean_target``;
the scoring functions compare strings exactly as given.
"""

import math
from collections.abc import Sequence
from typing import Any

# calc.py: topk_list
TOPK: tuple[int, ...] = (1, 3, 5, 10, 20, 50)


def clean_prediction(s: str) -> str:
    """One ``predict`` item as ``calc.py`` cleans it."""
    return s.strip('"\n').strip()


def clean_target(t: str | list[str]) -> str:
    """The ``output`` field as ``calc.py`` cleans it: a list or a plain string."""
    if isinstance(t, list):
        return t[0].strip('"').strip(" ")
    return t.strip(' \n"')


def first_hit(preds: Sequence[str], target: str) -> int | None:
    """0-based rank of the first exact match of ``target``, or None."""
    for rank, pred in enumerate(preds):
        if pred == target:
            return rank
    return None


def row_scores(preds: Sequence[str], target: str, ks: Sequence[int]) -> dict[str, float]:
    """``HR@K`` (0 or 1) and ``NDCG@K`` (``1 / log2(rank + 2)`` or 0) for each K."""
    rank = first_hit(preds, target)
    scores: dict[str, float] = {}
    for k in ks:
        hit = rank is not None and rank < k
        scores[f"HR@{k}"] = 1.0 if hit else 0.0
        scores[f"NDCG@{k}"] = 1.0 / math.log2(rank + 2) if hit and rank is not None else 0.0
    return scores


def evaluate_rows(
    pred_lists: Sequence[Sequence[str]],
    targets: Sequence[str],
    catalog: set[str] | None = None,
) -> dict[str, Any]:
    """Mean HR@K and NDCG@K over rows, as ``calc.py`` prints them.

    ``n_beam`` is the prediction count of the first row and K values above it are
    dropped, as in ``calc.py``. Shorter later rows are scored as they are; they
    cannot hit beyond their length. ``not_in_catalog`` counts predictions that are
    not in ``catalog``, row by row up to and including the first hit (a row without
    a hit counts all of them), as ``calc.py``'s ``CC``; it is None without a catalog.
    """
    if len(pred_lists) != len(targets):
        raise ValueError(f"{len(pred_lists)} prediction rows but {len(targets)} targets")
    if not pred_lists:
        raise ValueError("no rows to evaluate")
    n_beam = len(pred_lists[0])
    ks = [k for k in TOPK if k <= n_beam]
    sums = {f"{name}@{k}": 0.0 for k in ks for name in ("HR", "NDCG")}
    not_in_catalog = 0
    for preds, target in zip(pred_lists, targets):
        for key, value in row_scores(preds, target, ks).items():
            sums[key] += value
        if catalog is not None:
            for pred in preds:
                if pred not in catalog:
                    not_in_catalog += 1
                if pred == target:
                    break
    rows = len(pred_lists)
    lengths = [len(p) for p in pred_lists]
    result: dict[str, Any] = {key: total / rows for key, total in sums.items()}
    result.update(
        {
            "rows": rows,
            "n_beam": n_beam,
            "min_beams": min(lengths),
            "max_beams": max(lengths),
            "not_in_catalog": None if catalog is None else not_in_catalog,
        }
    )
    return result
