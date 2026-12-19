# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Canonical ``excluded_sids`` rows, shared by the frontend and the wire check.

Canonical rows are a C-contiguous int32 ``[n, width]`` array of non-negative
tokens whose rows strictly ascend in lexicographic order, so none repeats. The
frontend produces them with one sort; consumers verify them in O(n) and never
re-sort. The SID width and the vocabulary bound are platform admission checks.
"""

from __future__ import annotations

import numpy as np

# Tokens must fit the int32 wire; platform admission checks the model vocabulary.
SID_TOKEN_LIMIT = 1 << 31


def _check_range(rows: np.ndarray) -> None:
    if rows.size and (rows.min() < 0 or rows.max() >= SID_TOKEN_LIMIT):
        raise ValueError(f"tokens must be in [0, {SID_TOKEN_LIMIT})")


def canonical_sids(rows: np.ndarray) -> np.ndarray:
    """Return integer ``[n, width]`` rows sorted, without repeats, as C-contiguous int32."""
    _check_range(rows)
    width = rows.shape[1]
    bits = (int(rows.max()).bit_length() or 1) if rows.size else 1
    if 0 < width and width * bits < 64:
        # Rows packed into one int64 key order exactly like the rows, and one sort of the
        # keys is much faster than a lexsort over the columns.
        rows = rows.astype(np.int64, copy=False)
        keys = rows[:, 0].copy()
        for column in range(1, width):
            keys = (keys << bits) | rows[:, column]
        keys = np.unique(keys)
        out = np.empty((len(keys), width), dtype=np.int32)
        for column in range(width - 1, -1, -1):
            out[:, column] = keys & ((1 << bits) - 1)
            keys >>= bits
        return out
    rows = rows[np.lexsort(rows.T[::-1])]
    keep = np.ones(len(rows), dtype=bool)
    keep[1:] = (rows[1:] != rows[:-1]).any(axis=1)
    return np.ascontiguousarray(rows[keep], dtype=np.int32)


def check_canonical_sids(rows: np.ndarray) -> None:
    """Raise ``ValueError`` unless tokens are in range and rows strictly ascend."""
    _check_range(rows)
    before, after = rows[:-1], rows[1:]
    ahead = np.zeros(len(after), dtype=bool)
    tied = np.ones(len(after), dtype=bool)
    for column in range(rows.shape[1]):
        ahead |= tied & (after[:, column] > before[:, column])
        tied &= after[:, column] == before[:, column]
    if not ahead.all():
        raise ValueError("rows must be strictly ascending in lexicographic order, without repeats")
