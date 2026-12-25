# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host unit tests for the shared stable Top-K reference oracle."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.topk_reference import stable_beam_topk_reference

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_ties_break_by_ascending_request_local_flat_index() -> None:
    parent = torch.tensor([[1.0, 2.0]])
    local = torch.tensor([[[3.0, 1.0, 3.0], [2.0, 2.0, 0.0]]])
    # Flat scores: [4.0, 2.0, 4.0, 4.0, 4.0, 2.0] -> tied 4.0 at 0, 2, 3, 4.
    scores, indices = stable_beam_topk_reference(
        parent, local, None, batch=1, width=2, candidate_width=3, winners=4
    )
    assert scores.tolist() == [[4.0, 4.0, 4.0, 4.0]]
    assert indices.tolist() == [[0, 2, 3, 4]]


def test_signed_zero_is_canonicalized_to_positive_zero() -> None:
    parent = torch.tensor([[0.0, -0.0]])
    local = torch.tensor([[[-0.0, -1.0], [-0.0, 0.0]]])
    # Flat scores: [-0.0, -1.0, -0.0, 0.0] -> canonical +0.0 at 0, 2, 3.
    scores, indices = stable_beam_topk_reference(
        parent, local, None, batch=1, width=2, candidate_width=2, winners=3
    )
    assert indices.tolist() == [[0, 2, 3]]
    expected_zero_bits = torch.zeros((1, 3), dtype=torch.float32).view(torch.int32)
    assert torch.equal(scores.view(torch.int32), expected_zero_bits)


def test_nan_and_invalid_candidates_respect_mask_invalid_indices() -> None:
    parent = torch.tensor([[1.0, 2.0]])
    local = torch.tensor([[[float("nan"), 10.0], [3.0, 1.0]]])
    valid = torch.tensor([[[True, False], [True, False]]])
    # Valid flat indices: 0 (NaN -> -inf) and 2 (score 5.0). Invalid: 1, 3.
    unmasked_scores, unmasked_indices = stable_beam_topk_reference(
        parent,
        local,
        valid,
        batch=1,
        width=2,
        candidate_width=2,
        winners=4,
        mask_invalid_indices=False,
    )
    assert unmasked_indices.tolist() == [[2, 0, 1, 3]]
    assert unmasked_scores[0, 0].item() == 5.0
    assert torch.isneginf(unmasked_scores[0, 1:]).all().item()

    masked_scores, masked_indices = stable_beam_topk_reference(
        parent,
        local,
        valid,
        batch=1,
        width=2,
        candidate_width=2,
        winners=4,
        mask_invalid_indices=True,
    )
    assert masked_indices.tolist() == [[2, 0, -1, -1]]
    assert masked_scores[0, 0].item() == 5.0
    assert torch.isneginf(masked_scores[0, 1:]).all().item()


def test_all_invalid_request_returns_sentinel_indices_when_masked() -> None:
    parent = torch.tensor([[0.0, 0.0], [1.0, 2.0]])
    local = torch.tensor([[[5.0, 6.0], [7.0, 8.0]], [[1.0, 2.0], [3.0, 4.0]]])
    valid = torch.tensor([[[False, False], [False, False]], [[True, False], [False, True]]])
    scores, indices = stable_beam_topk_reference(
        parent,
        local,
        valid,
        batch=2,
        width=2,
        candidate_width=2,
        winners=3,
        mask_invalid_indices=True,
    )
    assert indices[0].tolist() == [-1, -1, -1]
    assert torch.isneginf(scores[0]).all().item()
    assert indices[1].tolist() == [3, 0, -1]
    assert scores[1, :2].tolist() == [6.0, 2.0]
    assert torch.isneginf(scores[1, 2]).item()


def test_matches_per_request_merge_oracle_across_batches() -> None:
    generator = torch.Generator().manual_seed(20261031)
    batch, width, candidate_width, winners = 3, 8, 6, 5
    cumulative = torch.randn((batch * width,), generator=generator)
    logprobs = torch.randn((batch * width, candidate_width), generator=generator)
    valid = torch.rand((batch * width, candidate_width), generator=generator) > 0.2

    got_scores, got_indices = stable_beam_topk_reference(
        cumulative,
        logprobs,
        valid,
        batch,
        width,
        candidate_width,
        winners,
        mask_invalid_indices=False,
    )
    for request in range(batch):
        rows = slice(request * width, (request + 1) * width)
        flat_scores = (cumulative[rows][:, None] + logprobs[rows]).reshape(-1)
        flat_scores = flat_scores.masked_fill(~valid[rows].reshape(-1), -float("inf"))
        order = torch.argsort(flat_scores, descending=True, stable=True)[:winners]
        assert torch.equal(got_indices[request], order.to(torch.int32))
        assert torch.equal(got_scores[request], flat_scores[order])
