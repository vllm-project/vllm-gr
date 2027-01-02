# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check dense HSTU feature preparation against a per-request reference."""

from itertools import pairwise

import pytest
import torch

from vllm_gr.models.hstu_features import try_prepare_uniform_hstu_features

pytestmark = pytest.mark.cpu_test


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "batch,history,targets", [(1, 1, 1), (2, 0, 3), (3, 5, 2), (4, 1024, 128)]
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])  # type: ignore[misc]
def test_uniform_features_match_per_request_layout(
    batch: int, history: int, targets: int, dtype: torch.dtype
) -> None:
    width = 2 * history + targets
    offsets = [i * width for i in range(batch + 1)]
    # Both worker buffers have unused capacity. Item times differ across
    # requests and are not interchangeable with the intervening action times.
    ids = torch.arange(batch * width + 3, dtype=dtype) % 97
    times = torch.arange(10, 10 + 2 * ids.numel(), dtype=torch.long)[::2]
    expected_items = []
    expected_actions = []
    expected_times = []
    expected_candidates: list[int] = []
    expected_indices: list[int] = []
    packed = 0
    for start, end in pairwise(offsets):
        stop = end - targets
        # Include action IDs below the vocabulary offset (clamped to zero).
        ids[start + 1 : stop : 2] += 89
        items = ids[start:stop:2].tolist()
        actions = [max(a - 97, 0) for a in ids[start + 1 : stop : 2].tolist()]
        timestamps = times[start:stop:2].tolist()
        candidates = ids[stop:end].tolist()
        expected_items.append(items + candidates)
        expected_actions.append(actions + [0] * targets)
        expected_times.append([7] + timestamps + [timestamps[-1] if timestamps else 0] * targets)
        expected_candidates.extend(candidates)
        packed += 1 + len(items) + targets
        expected_indices.extend(range(packed - targets, packed))

    result = try_prepare_uniform_hstu_features(
        ids,
        times,
        offsets,
        [targets] * batch,
        item_vocab_size=97,
        category_vocab_size=11,
        context_timestamps=torch.tensor([7]),
    )
    assert result is not None
    # The worker can overwrite both input buffers on its next request.
    ids.fill_(-1)
    times.fill_(-1)
    length = history + targets
    expected = {
        "item_ids": torch.tensor(expected_items),
        "category_ids": torch.tensor(expected_items) % 11,
        "actions": torch.tensor(expected_actions),
        "timestamps": torch.tensor(expected_times),
        "candidate_ids": torch.tensor(expected_candidates, dtype=dtype),
        "lengths": torch.tensor([length] * batch, dtype=torch.int32),
        "model_lengths": torch.tensor([length + 1] * batch, dtype=torch.int32),
        "target_counts": torch.tensor([targets] * batch, dtype=torch.int32),
        "token_index": torch.arange(packed),
        "candidate_index": torch.tensor(expected_indices),
    }
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "offsets,counts",
    [
        ([0], []),
        ([0, 3, 8], [1, 1]),  # unequal history lengths
        ([0, 4, 8], [2, 4]),  # equal raw widths but different targets
        ([0, 3, 5], [1, 2]),  # equal folded widths but different targets
        ([0, 4], [1]),  # incomplete history pair
        ([0, 2], [3]),
        ([0, 2], [0]),
        ([0, 3], [True]),
        ([0, 3], [1, 1]),
        ([1, 4], [1]),
        ([0, 9], [1]),  # beyond the worker buffer
    ],
)
def test_unsupported_batches_defer_to_general_path(offsets: list[int], counts: list[int]) -> None:
    assert (
        try_prepare_uniform_hstu_features(
            torch.arange(8),
            torch.arange(8),
            offsets,
            counts,
            item_vocab_size=97,
            category_vocab_size=11,
            context_timestamps=torch.tensor([0]),
        )
        is None
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "positions,context",
    [
        (torch.arange(2), torch.tensor([0])),  # truncated positions
        (torch.arange(3).view(1, 3), torch.tensor([0])),
        (torch.arange(3), torch.tensor([0, 1])),  # multiple context columns
        (torch.arange(3, dtype=torch.float32), torch.tensor([0])),
    ],
)
def test_incompatible_timestamp_layout(positions: torch.Tensor, context: torch.Tensor) -> None:
    result = try_prepare_uniform_hstu_features(
        torch.tensor([1, 98, 3]),
        positions,
        [0, 3],
        [1],
        item_vocab_size=97,
        category_vocab_size=11,
        context_timestamps=context,
    )
    assert result is None
