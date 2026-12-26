# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project


from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from vllm_gr.platforms.npu.backend.beam.state import PackedSuffixKV, advance_beams

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


BeamPath = tuple[tuple[int, ...], float, tuple[int, ...], bool]


def _reference_step(
    previous: list[list[BeamPath]] | None,
    ids: list[list[int]],
    scores: list[list[float]],
    mask: list[list[bool]],
    batch_size: int,
    output_width: int,
) -> tuple[list[list[BeamPath]], list[list[int]]]:
    """Scalar oracle: enumerate paths, then rank independently for each request."""
    if previous is None:
        previous = [[((), 0.0, (), True)] for _ in range(batch_size)]
    input_width = len(previous[0])
    k = len(ids[0])
    result = []
    parent_rows = []
    for b in range(batch_size):
        options = []
        for p, (history, prior, lineage, active) in enumerate(previous[b]):
            row = b * input_width + p
            for j in range(k):
                score = prior + scores[row][j]
                if active and mask[row][j] and math.isfinite(score):
                    options.append((score, p * k + j, history + (ids[row][j],), lineage + (p,)))
        options.sort(key=lambda x: (-x[0], x[1]))
        selected = options[:output_width]
        items = [(path, score, lineage, True) for score, _, path, lineage in selected]
        parents = [flat // k for _, flat, _, _ in selected]
        steps = len(previous[b][0][0]) + 1
        while len(items) < output_width:
            items.append(((0,) * steps, float("-inf"), (0,) * steps, False))
            parents.append(0)
        result.append(items)
        parent_rows.append(parents)
    return result, parent_rows


@pytest.mark.parametrize("batch_size", [1, 4])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("widths", "candidate_widths"),
    [((3, 3, 3), (3, 4, 2)), ((2, 4, 2), (4, 3, 2)), ((4, 2, 5), (4, 2, 3))],
)
def test_beam_state_matches_scalar_reference(
    batch_size: int, widths: tuple[int, ...], candidate_widths: tuple[int, ...]
) -> None:
    state: Any = None
    oracle = None
    for step, (output_width, k) in enumerate(zip(widths, candidate_widths, strict=True)):
        input_width = 1 if state is None else state.width
        rows = batch_size * input_width
        ids = torch.arange(rows * k, dtype=torch.int32).reshape(rows, k) + step * 100
        # Quarter-step scores give reproducible exact ties and cumulative scores.
        scores = -(ids.remainder(5).float()) * 0.25
        mask = ids.remainder(7) != 0
        if step == 1:
            scores[0, 0] = float("nan")
        oracle, expected_parents = _reference_step(
            oracle, ids.tolist(), scores.tolist(), mask.tolist(), batch_size, output_width
        )
        state, parents = advance_beams(
            state, ids, scores, mask, batch_size=batch_size, output_width=output_width
        )
        assert state.width == output_width
        assert state.steps == step + 1
        assert state.batch_size == batch_size
        assert state.sequences.tolist() == [[list(path) for path, _, _, _ in row] for row in oracle]
        assert state.parent_history is not None
        assert state.parent_history.tolist() == [
            [list(lineage) for _, _, lineage, _ in row] for row in oracle
        ]
        assert state.valid_mask.tolist() == [[valid for _, _, _, valid in row] for row in oracle]
        torch.testing.assert_close(
            state.scores, torch.tensor([[score for _, score, _, _ in row] for row in oracle])
        )
        assert parents.tolist() == expected_parents
        assert torch.equal(state.latest_token_ids, state.sequences[..., -1])

    # Returning fewer paths is independent of the retained width.
    result = state.results(1)
    assert result.width == 1
    assert state.width == widths[-1]
    assert torch.equal(result.sequences, state.sequences[:, :1])
    with pytest.raises(ValueError):
        state.results(widths[-1] + 1)


def test_repeated_parent_history_and_invalid_parent_cannot_revive() -> None:
    state, _ = advance_beams(
        None,
        torch.tensor([[11, 12, 13]], dtype=torch.int32),
        torch.tensor([[0.0, -2.0, -3.0]]),
        torch.tensor([[True, False, False]]),
        batch_size=1,
        output_width=3,
    )
    state, parents = advance_beams(
        state,
        torch.tensor([[21, 22, 23], [31, 32, 33], [41, 42, 43]], dtype=torch.int32),
        torch.tensor([[-1.0, -1.0, -2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        torch.ones((3, 3), dtype=torch.bool),
        batch_size=1,
        output_width=3,
    )
    assert parents.tolist() == [[0, 0, 0]]
    assert state.valid_mask.tolist() == [[True, True, True]]
    # Equal scores rank the lower candidate index first.
    assert state.sequences.tolist() == [[[11, 21], [11, 22], [11, 23]]]
    assert state.parent_history is not None
    assert state.parent_history.tolist() == [[[0, 0], [0, 0], [0, 0]]]


def test_all_invalid_request_remains_invalid_without_affecting_other_request() -> None:
    ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    scores = torch.zeros((2, 2))
    state, _ = advance_beams(
        None,
        ids,
        scores,
        torch.tensor([[False, False], [True, True]]),
        batch_size=2,
        output_width=2,
    )
    state, parents = advance_beams(
        state,
        torch.arange(8, dtype=torch.int32).reshape(4, 2),
        torch.zeros((4, 2)),
        torch.ones((4, 2), dtype=torch.bool),
        batch_size=2,
        output_width=2,
    )
    assert state.valid_mask.tolist() == [[False, False], [True, True]]
    assert torch.isneginf(state.scores[0]).all()
    assert state.sequences[0].tolist() == [[0, 0], [0, 0]]
    assert parents[0].tolist() == [0, 0]


@pytest.mark.parametrize("batch_size", [1, 4])  # type: ignore[misc]
@pytest.mark.parametrize("valid_steps", [2, 5])  # type: ignore[misc]
@pytest.mark.parametrize("target_width", [3, 4, 5])  # type: ignore[misc]
def test_suffix_reordering_matches_scalar_gather(
    batch_size: int, valid_steps: int, target_width: int
) -> None:
    # Explicitly cover contraction, same-width fan-out, and expansion.
    layers = ("layer0", "layer1")
    source = PackedSuffixKV(layers, batch_size, 4, 2, 5, 3, device="cpu", dtype=torch.float32)
    source.storage.fill_(float("nan"))
    source.reset()
    written = source.storage[..., :valid_steps, :]
    written.copy_(torch.arange(written.numel(), dtype=torch.float32).reshape(written.shape) + 1)
    original = source.storage.clone()
    parents = torch.tensor([[2, 0, 2, 1, 3][:target_width]] * batch_size)
    if target_width == 4:
        target = source
        scratch = source.new_scratch()
    else:
        target = PackedSuffixKV(
            layers, batch_size, target_width, 2, 5, 3, device="cpu", dtype=torch.float32
        )
        # A previously captured target bank can contain stale data.
        target.storage.fill_(float("nan"))
        scratch = None
    addresses = [t.data_ptr() for pair in target.caches.values() for t in pair]
    source.reorder_to(target, parents, scratch)
    assert target.storage.shape == (2, 2, batch_size, target_width, 2, 5, 3)
    for b in range(batch_size):
        for child, parent in enumerate(parents[b].tolist()):
            assert torch.equal(target.storage[:, :, b, child], original[:, :, b, parent])
    assert not target.storage[..., valid_steps:, :].any()
    assert addresses == [t.data_ptr() for pair in target.caches.values() for t in pair]
    assert all(t.is_contiguous() for pair in target.caches.values() for t in pair)
    # Duplicate children own independent storage.
    target.storage[:, :, 0, 0, :, :valid_steps, :].fill_(-1)
    assert torch.equal(target.storage[:, :, 0, 2], original[:, :, 0, 2])
    target.reset()
    assert not target.storage.any()


def test_captured_suffix_bank_mutation_outside_capture() -> None:
    # Startup captures create inference tensors; stage execution and sampling
    # may be entered by callers outside the graph's inference-mode context.
    with torch.inference_mode():
        bank = PackedSuffixKV(("layer",), 1, 2, 1, 3, 2, device="cpu", dtype=torch.float32)
        bank.storage.fill_(float("nan"))
    bank.reset()
    with torch.inference_mode():
        bank.storage[..., 0, :].fill_(5)
    scratch = bank.new_scratch()
    bank.reorder_to(bank, torch.tensor([[1, 1]]), scratch)
    assert torch.equal(bank.storage[..., 0, :], torch.full_like(bank.storage[..., 0, :], 5))
    assert not bank.storage[..., 1:, :].any()
