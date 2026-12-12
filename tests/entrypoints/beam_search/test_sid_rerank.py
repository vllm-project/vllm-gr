# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-side SID ranking over the public compact Beam output."""

import math
from unittest.mock import Mock

import pytest

from vllm_gr.outputs import CompactBeamSearchOutput, CompactBeamSearchSequence
from vllm_gr.rerank import rerank_sids

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_score_all_returned_sids_before_cutting_top_k() -> None:
    first = CompactBeamSearchSequence((10, 1, 2, 3, 20), -0.2, "length")
    second = CompactBeamSearchSequence((10, 1, 2, 4, 20), -0.5, "length")
    output = CompactBeamSearchOutput((first, second), prompt_token_ids=(1, 2, 4))
    values = {(1, 2, 4): 0.8, (9, 9, 9): 100.0}
    (winner,) = rerank_sids(output, values, weight=0.5, top_k=1, begin_token_id=10, end_token_id=20)
    assert winner.sequence is second
    assert winner.business_score == 0.8
    assert winner.rank_score == pytest.approx(-0.1)
    assert second.cumulative_logprob == -0.5
    assert output.sequences == (first, second)


def test_sparse_values_stable_ties_and_short_lists() -> None:
    first = CompactBeamSearchSequence((1, 2, 3), -1.0)
    second = CompactBeamSearchSequence((7, 2, 3), -2.0)
    third = CompactBeamSearchSequence((7, 8, 3), -3.0)
    output = CompactBeamSearchOutput((first, second, third))
    values = {(1, 2, 3): -2.0, (7, 8, 3): 1.0}
    ranked = rerank_sids(output, values, weight=1.0, top_k=10)
    assert [row.sequence for row in ranked] == [second, third, first]
    assert [row.rank_score for row in ranked] == [-2.0, -2.0, -3.0]
    assert ranked[0].business_score is None
    assert rerank_sids(CompactBeamSearchOutput(()), values, weight=1.0, top_k=1) == ()


def test_disabled_ranking_keeps_beam_order_without_lookups() -> None:
    first = CompactBeamSearchSequence((1, 2, 3), -2.0)
    second = CompactBeamSearchSequence((1, 2, 4), -1.0)
    output = CompactBeamSearchOutput((first, second))
    table = Mock()
    for values, weight in ((table, 0.0), (None, 1.0)):
        (winner,) = rerank_sids(output, values, weight=weight, top_k=1)
        assert winner.sequence is first
        assert winner.business_score is None
        assert winner.rank_score == first.cumulative_logprob
    table.get.assert_not_called()


@pytest.mark.parametrize("begin,end", [(10, None), (None, 20)])  # type: ignore[misc]
def test_single_boundary(begin: int | None, end: int | None) -> None:
    ids = tuple(i for i in (begin, 1, 2, 3, end) if i is not None)
    output = CompactBeamSearchOutput((CompactBeamSearchSequence(ids, -1.0),))
    (row,) = rerank_sids(
        output, {(1, 2, 3): 0.5}, weight=1, top_k=1, begin_token_id=begin, end_token_id=end
    )
    assert row.rank_score == -0.5


@pytest.mark.parametrize(  # type: ignore[misc]
    "ids", [(10, 1, 2, 20), (11, 1, 2, 3, 20), (10, 1, 2, 3, 21)]
)
def test_reject_incomplete_or_mismatched_sid(ids: tuple[int, ...]) -> None:
    output = CompactBeamSearchOutput((CompactBeamSearchSequence(ids, -1.0),))
    with pytest.raises(ValueError, match="three SID tokens"):
        rerank_sids(output, {}, weight=1, top_k=1, begin_token_id=10, end_token_id=20)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True])  # type: ignore[misc]
def test_reject_invalid_scores(value: float) -> None:
    output = CompactBeamSearchOutput((CompactBeamSearchSequence((1, 2, 3), -1.0),))
    with pytest.raises(ValueError, match="weight"):
        rerank_sids(output, {}, weight=value, top_k=1)
    with pytest.raises(ValueError, match="business score"):
        rerank_sids(output, {(1, 2, 3): value}, weight=1, top_k=1)


def test_reject_overflow_and_invalid_top_k() -> None:
    output = CompactBeamSearchOutput((CompactBeamSearchSequence((1, 2, 3), -1.0),))
    with pytest.raises(ValueError, match="rank score"):
        rerank_sids(output, {(1, 2, 3): 1e308}, weight=10, top_k=1)
    for k in (0, -1, True):
        with pytest.raises(ValueError, match="top_k"):
            rerank_sids(output, None, weight=0, top_k=k)
