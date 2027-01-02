# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Seeded ``excluded_sids`` rows and brute-force references for property tests.

The code under test sorts and de-duplicates rows with vectorized numpy; the
references here use Python sets and sorts instead.
"""

from __future__ import annotations

import numpy as np


def random_rows(seed: int, count: int, top: int, *, width: int = 3) -> np.ndarray:
    """Seeded unsorted int64 ``[count, width]`` tokens in ``[0, top]``, with ``top`` itself
    and a repeated row, so both the sort and the de-duplication have work."""
    rows = np.random.default_rng(seed).integers(0, top + 1, (count, width))
    rows[0, -1], rows[1] = top, rows[2]
    return rows


def canonical_rows(rows: np.ndarray) -> list[tuple[int, ...]]:
    """The distinct rows in lexicographic order."""
    return sorted(set(map(tuple, np.asarray(rows).tolist())))
