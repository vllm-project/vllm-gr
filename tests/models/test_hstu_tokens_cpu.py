# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the CPU boundary between HSTU request packing and device input."""

import pytest
import torch

from vllm_gr.models.hstu_tokens import validate_hstu_token_ids

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])  # type: ignore[misc]
def test_hstu_actions_use_the_model_vocabulary(dtype: torch.dtype) -> None:
    ids = torch.tensor([[0, 1, 4, 0], [4, 7, 0, 4]], dtype=dtype)
    original = ids.clone()
    validate_hstu_token_ids(ids, vocab_size=8, item_vocab_size=5, candidate_count=2)
    # A candidate-only batch is also valid, including a non-contiguous view.
    validate_hstu_token_ids(ids[:, 2:], vocab_size=8, item_vocab_size=5, candidate_count=2)
    torch.testing.assert_close(ids, original)


@pytest.mark.parametrize(  # type: ignore[misc]
    "column, bad_id, message",
    [
        (2, 5, "History item ID 5"),
        (3, 8, "Token id 8"),
        (1, -1, "Token id -1"),
        (4, 5, "Candidate ID 5"),
        (5, 6, "Candidate ID 6"),
        (5, 2**62, "out of vocabulary"),
    ],
)
def test_hstu_checks_every_row_and_column(column: int, bad_id: int, message: str) -> None:
    ids = torch.tensor([[0, 7, 1, 6, 3, 4], [2, 5, 4, 0, 1, 2]])
    ids[1, column] = bad_id
    with pytest.raises(ValueError, match=message):
        validate_hstu_token_ids(ids, vocab_size=8, item_vocab_size=5, candidate_count=2)


@pytest.mark.parametrize(  # type: ignore[misc]
    "ids",
    [
        torch.empty(0, 2, dtype=torch.long),
        torch.empty(1, 0, dtype=torch.long),
        torch.arange(4),
        torch.ones(1, 2),
        torch.ones(1, 2, device="meta", dtype=torch.long),
    ],
)
def test_hstu_requires_a_dense_cpu_integer_batch(ids: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="2D CPU"):
        validate_hstu_token_ids(ids, vocab_size=8, item_vocab_size=5, candidate_count=2)


@pytest.mark.parametrize(  # type: ignore[misc]
    "vocab, items, count, message",
    [
        (0, 5, 2, "vocab_size"),
        (8, 0, 2, "item_vocab_size"),
        (8, 5, 0, "candidate_count"),
        (8, 5, 5, "candidate_count"),
        (8, 5, 1, "pairs"),
    ],
)
def test_hstu_rejects_invalid_layout(vocab: int, items: int, count: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_hstu_token_ids(
            torch.ones(1, 4, dtype=torch.long),
            vocab_size=vocab,
            item_vocab_size=items,
            candidate_count=count,
        )
