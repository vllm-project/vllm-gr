# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check compact Catalog projection against full vocabulary scores."""

import pytest
import torch
from torch.nn import functional as F

from vllm_gr.constraints.scoring import score_selected_tokens
from vllm_gr.v1.worker.mlu.streaming_head import MLUConstrainedProjection

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


@pytest.mark.parametrize("tile_columns", [None, 3])
def test_streamed_head_preserves_full_vocabulary_scores_and_request_order(tile_columns):
    weight = torch.tensor([[0.0], [4.0], [-2.0], [3.0], [20.0], [4.0], [-5.0], [2.0]])
    # Each row can pick its own legal vocabulary; tokens 1 and 5 tie.
    ids = torch.tensor([[1, 5, 0], [1, 5, 0], [2, 3, 6], [2, 3, 6]])
    mask = torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 1], [1, 1, 1]], dtype=torch.bool)
    projector = MLUConstrainedProjection(
        weight, ids, mask, width=2, top_k=2, tile_columns=tile_columns
    )
    # Interleave native output groups and leave the second row inactive.
    projector.store(torch.tensor([[2.0], [1.0]]), ((1, 0, 1), (0, 0, 1)))
    projector.store(torch.tensor([[-1.0]]), ((1, 1, 2),))
    output = projector.output()
    candidates = output.candidates
    assert candidates.token_ids.tolist() == [[1, 5], [0, 0], [3, 2], [6, 2]]
    assert candidates.valid_mask.tolist() == [
        [True, True],
        [False, False],
        [True, True],
        [True, True],
    ]
    assert not output.invalid_rows.any()
    full_logits = F.linear(torch.tensor([[1.0], [0.0], [2.0], [-1.0]]), weight)
    expected = score_selected_tokens(
        full_logits, candidates.token_ids, candidates.valid_mask, torch.zeros(1)
    )
    torch.testing.assert_close(candidates.logprobs, expected)
    # The high-scoring token 4 is illegal but dominates normalization.
    assert candidates.logprobs[0, 0] < -10


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_streamed_head_keeps_invalid_row_signal_for_illegal_vocab(invalid):
    weight = torch.tensor([[1.0], [2.0], [3.0], [invalid]])
    ids = torch.tensor([[0, 1]])
    mask = torch.tensor([[False, False]])
    projector = MLUConstrainedProjection(weight, ids, mask, width=1, top_k=2, tile_columns=3)
    projector.store(torch.ones(1, 1), ((0, 0, 1),))
    output = projector.output()
    assert not output.candidates.valid_mask.any()
    assert bool(output.invalid_rows.item()) is (invalid != -float("inf"))
