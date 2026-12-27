# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

from vllm_gr.constraints.scoring import INVALID_LOGIT
from vllm_gr.ops.rec_constrained_topk import (
    rec_constrained_topk,
    rec_constrained_topk_torch,
)


def test_rec_constrained_topk_step_zero_filters_and_normalizes() -> None:
    logits = torch.tensor([[0.0, 3.0, 2.0, 1.0]])
    tokens, logprobs = rec_constrained_topk(
        logits,
        torch.empty((1, 0), dtype=torch.int32),
        torch.tensor([0, 2, 3], dtype=torch.int32),
        torch.zeros(5, dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        torch.empty(0, dtype=torch.int64),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        torch.ones(1),
        current_step=0,
        top_k=2,
    )
    assert tokens.tolist() == [[2, 3]]
    expected = torch.log_softmax(logits, dim=1)[0, torch.tensor([2, 3])]
    torch.testing.assert_close(logprobs[0], expected)


def test_rec_constrained_topk_step_one_uses_prefix_csr() -> None:
    logits = torch.tensor([[0.0, 4.0, 2.0, 3.0]]).expand(3, -1)
    tokens, scores = rec_constrained_topk(
        logits,
        torch.tensor([[1], [-1], [4]], dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        torch.tensor([0, 0, 2, 3, 3], dtype=torch.int32),
        torch.tensor([1, 3, 0], dtype=torch.int32),
        torch.empty(0, dtype=torch.int64),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        torch.ones(1),
        current_step=1,
        top_k=2,
    )
    assert tokens[0].tolist() == [1, 3]
    assert (scores[1:] == INVALID_LOGIT).all()


def test_rec_constrained_topk_step_two_uses_pair_table() -> None:
    logits = torch.tensor([[0.0, 4.0, 2.0, 3.0]]).expand(3, -1)
    # All three pairs encode to 6, but only the first is a valid prefix.
    tokens, scores = rec_constrained_topk(
        logits,
        torch.tensor([[1, 2], [0, 6], [2, -2]], dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        torch.tensor([0, 0, 0, 0, 0], dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        torch.tensor([1 * 4 + 2], dtype=torch.int64),
        torch.tensor([0, 2], dtype=torch.int32),
        torch.tensor([1, 3], dtype=torch.int32),
        torch.ones(1),
        current_step=2,
        top_k=2,
    )
    assert tokens[0].tolist() == [1, 3]
    assert (scores[1:] == INVALID_LOGIT).all()


def test_rec_constrained_topk_step_zero_drops_nan_candidates() -> None:
    # A NaN candidate must sort last (mirroring the fused CUDA kernel), not
    # be treated as the largest value and win selection.  The NaN candidate
    # stays in the shared window, so the row's logprobs surface the engine's
    # protocol error (NaN -> beam_device_error).
    logits = torch.tensor([[0.0, 3.0, float("nan"), 1.0]])
    tokens, logprobs = rec_constrained_topk(
        logits,
        torch.empty((1, 0), dtype=torch.int32),
        torch.tensor([0, 2, 3], dtype=torch.int32),
        torch.zeros(5, dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        torch.empty(0, dtype=torch.int64),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        torch.ones(1),
        current_step=0,
        top_k=2,
    )
    # Candidate token 2 is NaN; {3, 0} win selection with finite candidates.
    assert tokens.tolist() == [[3, 0]]
    assert torch.isnan(logprobs).all()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("step", [1, 2])  # type: ignore[misc]
def test_rec_constrained_topk_bucketed_degree_bounds(step: int) -> None:
    # Both compact prefixes [1] and [1, 2] allow tokens 1..4.
    logits = torch.arange(5, dtype=torch.float32).reshape(1, 5)
    inputs = (
        logits,
        torch.tensor([[1, 2]], dtype=torch.int32)[:, :step],
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([0, 0, 4, 4, 4, 4], dtype=torch.int32),
        torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        torch.tensor([6, 7, 8, 9], dtype=torch.int64),
        torch.tensor([0, 1, 5, 6, 7], dtype=torch.int32),
        torch.tensor([1, 1, 2, 3, 4, 1, 1], dtype=torch.int32),
        torch.tensor(1.0),
        step,
        1,
    )
    name = f"max_prefix{step}_degree"
    for bound in (2, 3):
        with pytest.raises(ValueError, match=name):
            rec_constrained_topk_torch(*inputs, **{name: bound})

    auto = rec_constrained_topk(*inputs)
    explicit = rec_constrained_topk_torch(*inputs, **{name: 4})
    assert auto[0].tolist() == [[4]]
    torch.testing.assert_close(auto[1], logits.log_softmax(dim=1)[:, 4:])
    torch.testing.assert_close(explicit, auto, rtol=0, atol=0)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("step", [1, 2])  # type: ignore[misc]
def test_rec_constrained_topk_bucketed_temperatures(step: int) -> None:
    # Each bucket has two rows, but temperatures belong to the full batch.
    logits = torch.arange(5, dtype=torch.float32).repeat(4, 1)
    inputs = (
        logits,
        torch.tensor([[1, 1], [2, 1]] * 2, dtype=torch.int32)[:, :step],
        torch.tensor([1, 2], dtype=torch.int32),
        torch.tensor([0, 0, 4, 6, 6, 6], dtype=torch.int32),
        torch.tensor([1, 2, 3, 4, 1, 2], dtype=torch.int32),
        torch.tensor([6, 7, 8, 9, 11, 12], dtype=torch.int64),
        torch.tensor([0, 4, 5, 6, 7, 9, 10], dtype=torch.int32),
        torch.tensor([1, 2, 3, 4, 1, 1, 1, 1, 2, 1], dtype=torch.int32),
    )
    temps = torch.tensor([1.0, 2.0, 0.5, 3.0])
    for invalid in (temps[:2], temps[None, :]):
        with pytest.raises(ValueError, match="temperatures"):
            rec_constrained_topk(*inputs, invalid, step, 1)

    tokens, scores = rec_constrained_topk(*inputs, temps, step, 1)
    assert tokens.tolist() == [[4], [2], [4], [2]]
    expected = (logits / temps[:, None]).log_softmax(dim=1)
    torch.testing.assert_close(scores, expected.gather(1, tokens))


pytestmark = pytest.mark.cpu_test
