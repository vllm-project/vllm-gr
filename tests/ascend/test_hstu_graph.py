# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the same offline path before, during and after graph replay."""

import pytest
import torch

from vllm_gr.models.hstu_features import UniformHSTUFeatures
from vllm_gr.platforms.npu.hstu_graph import UniformHSTURanker


def _ranker(device: str) -> UniformHSTURanker:
    def score(features: UniformHSTUFeatures, users: torch.Tensor) -> torch.Tensor:
        items = features["item_ids"]
        times = features["timestamps"]
        return (items[:, -2:] + items[:, :1] + times[:, -2:] + users[:, None]).float()

    return UniformHSTURanker(
        score,
        batch_size=2,
        history_length=2,
        candidate_count=2,
        vocab_size=40,
        item_vocab_size=32,
        category_vocab_size=4,
        user_vocab_size=8,
        context_timestamps=torch.zeros(1, device=device, dtype=torch.long),
    )


def _batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = torch.tensor([[1, 33, 2, 34, 3, 3], [2, 35, 1, 36, 6, 7]])
    positions = torch.arange(12).reshape(2, 6)
    return ids, positions, torch.tensor([3, 7])


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_hstu_offline_batch() -> None:
    native = pytest.importorskip("vllm.logprobs")
    ranker = _ranker("cpu")
    ids, times, users = _batch()
    assert ranker.rank(ids.int(), times, users) == [
        [None, {3: native.Logprob(9.0, rank=0)}, {3: native.Logprob(9.0, rank=0)}],
        [None, {6: native.Logprob(23.0, rank=0)}, {7: native.Logprob(24.0, rank=0)}],
    ]
    with pytest.raises(ValueError, match="positions"):
        ranker.rank(ids, times[:, :-1], users)
    with pytest.raises(ValueError, match="user ID"):
        ranker.rank(ids, times, users + 1)
    with pytest.raises(RuntimeError, match="NPU"):
        ranker.capture(ids, times, users)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_equal_packed_width_with_different_candidate_boundaries() -> None:
    native = pytest.importorskip("vllm.logprobs")

    def score(features: UniformHSTUFeatures, users: torch.Tensor) -> torch.Tensor:
        return features["candidate_ids"].reshape(users.numel(), -1).float()

    ids = torch.tensor([[1, 33, 2, 3, 4, 5]])
    positions = torch.arange(6).view(1, 6)
    users = torch.tensor([0])
    for history_length, candidates in ((2, [4, 5]), (1, [2, 3, 4, 5])):
        ranker = UniformHSTURanker(
            score,
            batch_size=1,
            history_length=history_length,
            candidate_count=len(candidates),
            vocab_size=40,
            item_vocab_size=32,
            user_vocab_size=8,
            category_vocab_size=4,
            context_timestamps=torch.zeros(1, dtype=torch.long),
        )
        expected = [{item: native.Logprob(float(item), rank=0)} for item in candidates]
        assert ranker.rank(ids, positions, users) == [[None, *expected]]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_action_offset_is_independent_of_item_table() -> None:
    native = pytest.importorskip("vllm.logprobs")

    def score(features: UniformHSTUFeatures, users: torch.Tensor) -> torch.Tensor:
        return features["actions"][:, :1].float()

    ranker = UniformHSTURanker(
        score,
        batch_size=1,
        history_length=1,
        candidate_count=1,
        vocab_size=16,
        item_vocab_size=5,
        input_item_vocab_size=8,
        user_vocab_size=2,
        category_vocab_size=4,
        context_timestamps=torch.zeros(1, dtype=torch.long),
    )
    ids = torch.tensor([[4, 9, 3]])
    times = torch.arange(3).view(1, 3)
    users = torch.tensor([0])
    assert ranker.rank(ids, times, users) == [[None, {3: native.Logprob(1.0, rank=0)}]]
    ids[0, -1] = 5
    with pytest.raises(ValueError, match="Candidate ID"):
        ranker.rank(ids, times, users)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_reject_nonfinite_scores_after_host_conversion() -> None:
    def score(features: UniformHSTUFeatures, users: torch.Tensor) -> torch.Tensor:
        return torch.full((2, 2), 1e100, dtype=torch.float64)

    ranker = UniformHSTURanker(
        score,
        batch_size=2,
        history_length=2,
        candidate_count=2,
        vocab_size=40,
        item_vocab_size=32,
        user_vocab_size=8,
        category_vocab_size=4,
        context_timestamps=torch.zeros(1, dtype=torch.long),
    )
    with pytest.raises(ValueError, match="finite"):
        ranker.rank(*_batch())


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_hstu_graph_replay() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    ids, times, users = _batch()
    ranker = _ranker("npu")
    reference = _ranker("cpu")
    expected = reference.rank(ids, times, users)
    ranker.capture(ids, times, users)
    try:
        first = ranker.rank(ids, times, users)
        ids[:, -2:].add_(7)
        ids[:, 0].add_(1)
        times.mul_(2)
        users.sub_(1)
        second = ranker.rank(ids.int(), times, users)
        assert second == reference.rank(ids, times, users)
        assert first == expected
        assert first != second
        with torch.npu.stream(torch.npu.Stream()):
            assert ranker.rank(ids, times, users) == second
        # A different partition of the same tokens invalidates attention offsets.
        flat = ids.reshape(1, 12).clone()
        changed = (flat, times.reshape(1, 12), users[:1])
        with pytest.raises(ValueError, match="shape"):
            ranker.rank(*changed)
        ids[0, -1] = 32
        with pytest.raises(ValueError, match="Candidate ID"):
            ranker.rank(ids, times, users)
        assert ranker.replays == 2
    finally:
        ranker.close()
    assert ranker.rank(*_batch()) == expected
    assert ranker.replays == 2
