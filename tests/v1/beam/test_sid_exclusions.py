# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Canonical ``excluded_sids`` rows: one sort on the frontend, one linear check after."""

import numpy as np
import pytest

from tests.helpers.sid_lists import canonical_rows, random_rows
from vllm_gr.v1.beam.sid_exclusions import canonical_sids, check_canonical_sids

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_TOP = 2**31 - 1


@pytest.mark.parametrize("width", [1, 3, 4, 5])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "dtype,top",
    [
        (np.uint16, 1),
        (np.int64, 176_383),
        (np.uint64, 2**21 - 1),
        (np.int32, 2**21),
        (np.int64, _TOP),
    ],
)
def test_canonical_sids_matches_sorted_unique_rows(dtype: type, top: int, width: int) -> None:
    # Small tokens take a packed-key sort, large ones a lexsort; both must give these rows.
    rows = random_rows(top + width, 300, top, width=width).astype(dtype)
    result = canonical_sids(rows)
    assert result.dtype == np.int32 and result.flags.c_contiguous
    assert list(map(tuple, result.tolist())) == canonical_rows(rows)
    # Canonical rows pass the check and come back unchanged.
    check_canonical_sids(result)
    assert canonical_sids(result).tolist() == result.tolist()
    assert canonical_sids(rows[:0]).shape == (0, width)


@pytest.mark.parametrize("token", [-1, _TOP + 1])  # type: ignore[misc]
def test_tokens_outside_int32_are_refused(token: int) -> None:
    rows = np.array([[0, 0, 0], [1, token, 2]], dtype=np.int64)
    with pytest.raises(ValueError, match=rf"tokens must be in \[0, {_TOP + 1}\)"):
        canonical_sids(rows)


@pytest.mark.parametrize(  # type: ignore[misc]
    "rows",
    # A repeat, and an earlier column that outranks larger later ones.
    [[[0, 9, 9], [0, 9, 9]], [[1, 0, 0], [0, _TOP, _TOP]]],
)
def test_check_refuses_rows_that_do_not_strictly_ascend(rows: list[list[int]]) -> None:
    with pytest.raises(ValueError, match="strictly ascending"):
        check_canonical_sids(np.array(rows, dtype=np.int32))
