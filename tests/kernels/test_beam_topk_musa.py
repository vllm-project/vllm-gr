# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import math

import pytest
import torch

from vllm_gr.platforms.musa.topk import full_vocabulary_topk_out

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("candidate_width", [2, 3, 4, 6])  # type: ignore[misc]
def test_full_vocabulary_topk_handles_ties_and_invalid_rows(candidate_width: int) -> None:
    logits = torch.tensor(
        [[2.0, 2.0, 1.0, torch.nan], [torch.inf, torch.nan, -torch.inf, torch.nan]]
    )
    token_ids = torch.empty((2, candidate_width), dtype=torch.int32)
    logprobs = torch.empty((2, candidate_width))
    valid_mask = torch.empty((2, candidate_width), dtype=torch.bool)
    valid_counts = torch.empty(2, dtype=torch.int32)

    full_vocabulary_topk_out(
        logits, torch.tensor([0.0, 2.0]), token_ids, logprobs, valid_mask, valid_counts
    )

    count = min(3, candidate_width)
    padding = candidate_width - count
    assert token_ids.tolist() == [list(range(count)) + [-1] * padding, [-1] * candidate_width]
    assert valid_counts.tolist() == [count, 0]
    assert valid_mask.tolist() == [[True] * count + [False] * padding, [False] * candidate_width]
    torch.testing.assert_close(logprobs[0, :count], logits[0, :3].log_softmax(dim=0)[:count])
    assert torch.isneginf(logprobs[0, count:]).all()
    assert torch.isneginf(logprobs[1]).all()


def test_full_vocabulary_topk_normalizes_low_temperature_ties() -> None:
    logits = torch.tensor([[32.0, 32.0]])
    token_ids = torch.empty_like(logits, dtype=torch.int32)
    logprobs = torch.empty_like(logits)
    valid_mask = torch.empty_like(logits, dtype=torch.bool)
    valid_counts = torch.empty(1, dtype=torch.int32)

    full_vocabulary_topk_out(
        logits, torch.tensor([1e-6]), token_ids, logprobs, valid_mask, valid_counts
    )

    assert token_ids.tolist() == [[0, 1]]
    torch.testing.assert_close(logprobs, torch.full_like(logits, -math.log(2.0)))
