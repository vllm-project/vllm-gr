# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare MLU's physical Beam rows against the logical CPU reference."""

from unittest.mock import Mock

import pytest
import torch

from vllm_gr.constraints.backend import ConstraintBackend, ConstraintOutput
from vllm_gr.v1.beam.batch_contracts import BeamOutputOptions
from vllm_gr.v1.beam.cpu_reference import (
    BeamItemCandidates,
    normalize_constraint_candidates,
    select_final_sequences,
    select_initial_beams,
    select_next_beams,
)
from vllm_gr.v1.worker.mlu.beam_state import MLUBeamState

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_WIDTH = 4


def _candidates(rows: list[list[tuple[int, float]]], *, width: int = _WIDTH) -> ConstraintOutput:
    tokens = torch.zeros((len(rows), width), dtype=torch.int32)
    scores = torch.zeros_like(tokens, dtype=torch.float32)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    for index, row in enumerate(rows):
        for rank, (token, score) in enumerate(row):
            tokens[index, rank] = token
            scores[index, rank] = score
            mask[index, rank] = True
    return ConstraintOutput(tokens, scores, mask)


def _logical_candidates(
    output: ConstraintOutput, num_parents: int
) -> tuple[BeamItemCandidates, ...]:
    scores = output.logprobs[:num_parents]
    return (
        normalize_constraint_candidates(
            item_index=0,
            parent_beam_indices=list(range(num_parents)),
            token_ids=output.token_ids[:num_parents].numpy(),
            logprobs=scores.numpy(),
            valid_mask=(output.valid_mask[:num_parents] & scores.isfinite()).numpy(),
        ),
    )


def test_beam_state_matches_reference_with_ties_repeated_parents_and_padding() -> None:
    state = MLUBeamState(device=torch.device("cpu"), beam_width=_WIDTH, temperature=0)
    initial = _candidates([[(10, -1.0), (11, -1.0), (12, -2.0)]])
    decode = _candidates(
        [
            [(20, -0.75), (21, -0.75)],
            [(22, float("-inf"))],
            [(23, -0.125)],
            [(29, 0.0)],
        ]
    )
    final = _candidates(
        [
            [(30, -0.875), (31, -0.875)],
            [(32, -0.125)],
            [(33, -0.5)],
            [(39, 0.0)],
        ]
    )
    backend = Mock(spec=ConstraintBackend)
    backend.select.side_effect = [initial, decode, final]

    assert state.advance(torch.zeros(1, 40), backend, item_index=0) is None
    first = select_initial_beams(_logical_candidates(initial, 1), beam_width=_WIDTH)
    assert state.active_mask.tolist() == [True, True, True, False]
    assert state.input_ids.tolist() == [10, 11, 12, 0]

    logits = torch.zeros(_WIDTH, 40)
    logits[-1, 0] = float("inf")
    logits[-1, 1] = float("nan")
    assert state.advance(logits, backend, item_index=0) is None
    second = select_next_beams(first, _logical_candidates(decode, first.items[0].num_active_beams))
    assert state.active_mask.tolist() == [True, True, True, False]
    assert state.parent_ids.tolist() == [0, 0, 2, 0]
    assert state.input_ids.tolist() == [20, 21, 23, 0]

    assert state.advance(logits, backend, item_index=0) is None
    expected = (
        select_final_sequences(
            second,
            _logical_candidates(final, second.items[0].num_active_beams),
            beam_width=_WIDTH,
            num_return_sequences=_WIDTH,
        )
        .items[0]
        .sequences
    )
    sequences = state.final_sequences(BeamOutputOptions(_WIDTH, True, True, True))
    assert [beam.token_ids for beam in sequences] == [beam.token_ids for beam in expected]
    assert [beam.parent_beam_indices for beam in sequences] == [
        beam.parent_beam_indices for beam in expected
    ]
    assert [beam.cumulative_logprob for beam in sequences] == [
        beam.cumulative_logprob for beam in expected
    ]


def test_beam_state_uses_candidate_stride_for_parent_rows() -> None:
    state = MLUBeamState(device=torch.device("cpu"), beam_width=_WIDTH, temperature=0)
    initial = _candidates([[(10, -1.0), (11, -2.0), (12, -3.0), (13, -4.0)]])
    decode = _candidates(
        [
            [(20, -4.0), (21, -5.0), (22, -6.0), (23, -7.0), (24, -1.5)],
            [(25, -0.125), (26, -0.25)],
            [(27, -5.0)],
            [(28, -0.25)],
        ],
        width=5,
    )
    final = _candidates(
        [[(30, -4.0)], [(31, -2.0)], [(32, -1.0)], [(33, -1.0), (34, -0.5)]],
        width=6,
    )
    backend = Mock(spec=ConstraintBackend)
    backend.select.side_effect = [initial, decode, final]

    assert state.advance(torch.zeros(1, 40), backend, item_index=0) is None
    assert state.advance(torch.zeros(_WIDTH, 40), backend, item_index=0) is None
    assert state.parent_ids.tolist() == [0, 1, 1, 3]
    assert state.input_ids.tolist() == [24, 25, 26, 28]
    assert state.advance(torch.zeros(_WIDTH, 40), backend, item_index=0) is None

    first = select_initial_beams(_logical_candidates(initial, 1), beam_width=_WIDTH)
    second = select_next_beams(first, _logical_candidates(decode, _WIDTH))
    expected = (
        select_final_sequences(
            second,
            _logical_candidates(final, _WIDTH),
            beam_width=_WIDTH,
            num_return_sequences=_WIDTH,
        )
        .items[0]
        .sequences
    )
    actual = state.final_sequences(BeamOutputOptions(_WIDTH, True, True, True))
    assert [
        (beam.token_ids, beam.parent_beam_indices, beam.cumulative_logprob) for beam in actual
    ] == [(beam.token_ids, beam.parent_beam_indices, beam.cumulative_logprob) for beam in expected]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("logit", "expected"),
    [
        (0.0, "no_valid_beams"),
        (float("nan"), "beam_device_error"),
        (float("inf"), "beam_device_error"),
    ],
)
def test_beam_state_distinguishes_no_candidate_from_bad_active_logits(
    logit: float, expected: str
) -> None:
    state = MLUBeamState(device=torch.device("cpu"), beam_width=_WIDTH, temperature=0)
    backend = Mock(spec=ConstraintBackend)
    backend.select.return_value = _candidates([[(1, float("-inf"))]])
    failure = state.advance(torch.tensor([[logit, 0.0]]), backend, item_index=0)
    assert failure is not None and failure.code == expected
