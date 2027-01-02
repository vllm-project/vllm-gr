# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Brute-force numpy reference for SID step 2 with per-prompt ``excluded_sids``.

Each row keeps the legal children of its ``(a, b)`` prefix that its own prompt
does not exclude, scored by the unmasked, temperature-scaled log-softmax of
the whole logits window. Equal scores keep ascending column order, as both
select ops break ties by the lower token id; fixtures keep legal ``-inf``
children off rows with a list, where they would tie with the masked children.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def oracle_step2(
    logits: np.ndarray,
    prefixes: np.ndarray,
    row_prompts: np.ndarray,
    excluded_sids: Sequence[np.ndarray | None],
    temperatures: np.ndarray | float,
    top_k: int,
    *,
    vocab_offset: int,
    legal_children: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(token_ids, logprobs, counts)``; slots past a row's count hold -1 and -inf.

    ``logits`` is the ``[rows, cols]`` window whose column 0 is global token
    ``vocab_offset``. With ``legal_children`` (bool, same shape) a legal ``-inf``
    child is a valid ``-inf`` pick after the finite ones, as in the table op;
    without it every finite column is a child, as in the unconstrained op.
    """
    scaled = np.asarray(logits, dtype=np.float64)
    rows, cols = scaled.shape
    temps = np.broadcast_to(np.asarray(temperatures, dtype=np.float64).reshape(-1), (rows,))
    scaled = scaled / np.where(temps == 0, 1.0, temps)[:, None]
    peak = scaled.max(axis=1, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    logprobs = scaled - peak - np.log(np.exp(scaled - peak).sum(axis=1, keepdims=True))
    banned = {
        (prompt, *sid)
        for prompt, sids in enumerate(excluded_sids)
        if sids is not None
        for sid in np.asarray(sids).reshape(-1, 3).tolist()
    }
    legal = np.isfinite(logprobs) if legal_children is None else legal_children
    token_ids = np.full((rows, top_k), -1, dtype=np.int64)
    out = np.full((rows, top_k), -np.inf)
    counts = np.zeros(rows, dtype=np.int64)
    for row in range(rows):
        prompt, a, b = int(row_prompts[row]), int(prefixes[row, 0]), int(prefixes[row, 1])
        kept = [
            int(col)
            for col in np.flatnonzero(legal[row])
            if (prompt, a, b, int(col) + vocab_offset) not in banned
        ]
        kept = sorted(kept, key=lambda col: -logprobs[row, col])[:top_k]
        counts[row] = len(kept)
        token_ids[row, : len(kept)] = np.asarray(kept, dtype=np.int64) + vocab_offset
        out[row, : len(kept)] = logprobs[row, kept]
    return token_ids, out, counts
