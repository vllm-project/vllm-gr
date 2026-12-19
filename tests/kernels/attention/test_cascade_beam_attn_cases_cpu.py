# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check that the reduced CUDA cascade case table keeps its coverage."""

from itertools import combinations, product

import pytest

from tests.kernels.attention.cascade_beam_attn_cases import (
    GPU_BATCH_SIZES,
    GPU_BEAM_WIDTHS,
    GPU_BLOCK_SIZES,
    GPU_CASCADE_CASES,
    GPU_CASES,
    GPU_DTYPES,
    GPU_FA_VERSIONS,
    GPU_HEAD_SIZES,
    GPU_SOFT_CAPS,
    NUM_HEADS,
    GpuCase,
)

pytestmark = pytest.mark.cpu_test

_VALUES = (
    GPU_BATCH_SIZES,
    GPU_BEAM_WIDTHS,
    GPU_CASES,
    NUM_HEADS,
    GPU_HEAD_SIZES,
    GPU_DTYPES,
    GPU_BLOCK_SIZES,
    GPU_SOFT_CAPS,
)
_SMALLEST = (GPU_BATCH_SIZES[0], GPU_BEAM_WIDTHS[0], GPU_HEAD_SIZES[0], GPU_BLOCK_SIZES[0])
_LARGEST = (GPU_BATCH_SIZES[-1], GPU_BEAM_WIDTHS[-1], GPU_HEAD_SIZES[-1], GPU_BLOCK_SIZES[-1])


def _rows(fa_version: int) -> list[GpuCase]:
    return [case for case in GPU_CASCADE_CASES if case[8] == fa_version]


# CI cards without Hopper skip FA3, so each FA version must keep the coverage
# on its own.
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("fa_version", GPU_FA_VERSIONS)  # type: ignore[misc]
def test_every_case_and_head_layout_keeps_all_variants_and_shape_corners(fa_version: int) -> None:
    assert len(set(GPU_CASCADE_CASES)) == len(GPU_CASCADE_CASES)
    for seq_lens, num_heads in product(GPU_CASES, NUM_HEADS):
        rows = [c for c in _rows(fa_version) if c[2] == seq_lens and c[3] == num_heads]
        assert {(c[5], c[7]) for c in rows} == set(product(GPU_DTYPES, GPU_SOFT_CAPS))
        shapes = {(c[0], c[1], c[4], c[6]) for c in rows}
        assert {_SMALLEST, _LARGEST} <= shapes


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("fa_version", GPU_FA_VERSIONS)  # type: ignore[misc]
def test_every_two_parameters_take_every_pair_of_values(fa_version: int) -> None:
    rows = _rows(fa_version)
    for left, right in combinations(range(len(_VALUES)), 2):
        seen = {(case[left], case[right]) for case in rows}
        assert set(product(_VALUES[left], _VALUES[right])) <= seen, (left, right)
