# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare eager Beam state transitions and final ranking with the CPU oracle."""

from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_gr.constraints.backend import ConstraintBackend, ConstraintOutput
from vllm_gr.v1.beam.batch_contracts import BeamBatchFailure, BeamOutputOptions
from vllm_gr.v1.beam.cpu_reference import (
    BeamItemCandidates,
    normalize_constraint_candidates,
    select_final_sequences,
    select_initial_beams,
    select_next_beams,
)
from vllm_gr.v1.worker.mlu.beam_state import MLUBeamState

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]

_WIDTH = 4
_ITEM = 0


def _candidates(rows: list[list[tuple[int, float]]]) -> ConstraintOutput:
    tokens = torch.zeros((len(rows), _WIDTH), dtype=torch.int32)
    scores = torch.zeros_like(tokens, dtype=torch.float32)
    valid = torch.zeros_like(tokens, dtype=torch.bool)
    for row, entries in enumerate(rows):
        for rank, (token, score) in enumerate(entries):
            tokens[row, rank] = token
            scores[row, rank] = score
            valid[row, rank] = True
    return ConstraintOutput(tokens, scores, valid)


def _oracle_inputs(candidates: ConstraintOutput, rows: int) -> tuple[BeamItemCandidates, ...]:
    return (
        normalize_constraint_candidates(
            item_index=_ITEM,
            parent_beam_indices=list(range(rows)),
            token_ids=candidates.token_ids[:rows].numpy(),
            logprobs=candidates.logprobs[:rows].numpy(),
            valid_mask=(candidates.valid_mask & candidates.logprobs.isfinite())[:rows].numpy(),
        ),
    )


class TestMLUBeamState(unittest.TestCase):
    def setUp(self) -> None:
        self.state = MLUBeamState(device=torch.device("cpu"), beam_width=_WIDTH, temperature=0.0)
        self.backend = Mock(spec=ConstraintBackend)

    def _advance(
        self, candidates: ConstraintOutput, logits: torch.Tensor | None = None
    ) -> BeamBatchFailure | None:
        self.backend.select.return_value = candidates
        if logits is None:
            logits = torch.zeros((candidates.token_ids.shape[0], 256), dtype=torch.bfloat16)
        read_scalar = torch.Tensor.item
        control_reads: list[torch.dtype] = []

        def read_control(tensor: torch.Tensor) -> int:
            self.assertEqual(tensor.numel(), 1)
            control_reads.append(tensor.dtype)
            return int(read_scalar(tensor))

        with (
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError("unexpected host copy")),
            patch.object(torch.Tensor, "item", read_control),
        ):
            failure: BeamBatchFailure | None = self.state.advance(
                logits, self.backend, item_index=_ITEM
            )
        self.assertEqual(control_reads, [torch.int32])
        return failure

    def test_prefill_decode_and_terminal_order_match_reference(self) -> None:
        prefill = _candidates([[(10, -0.125), (20, -0.25)]])
        oracle = select_initial_beams(_oracle_inputs(prefill, 1), beam_width=_WIDTH)
        self.assertIsNone(self._advance(prefill))
        self.assertEqual(self.state.input_ids.tolist(), [10, 20, 0, 0])
        self.assertEqual(self.state.active_mask.tolist(), [True, True, False, False])

        decode = _candidates(
            [
                [(11, -0.25), (12, -0.5), (13, -0.5)],
                [(21, -0.125), (22, -0.375), (23, -1.0)],
                [(99, float("inf"))],
                [],
            ]
        )
        oracle = select_next_beams(oracle, _oracle_inputs(decode, 2))
        logits = torch.zeros((_WIDTH, 256))
        logits[2, 0] = float("inf")
        logits[3, 0] = float("nan")
        self.assertIsNone(self._advance(decode, logits))
        paths = oracle.items[0].beams
        self.assertEqual(self.state.input_ids.tolist(), [path.token_ids[-1] for path in paths])
        self.assertEqual(self.state.parent_ids.tolist(), [0, 0, 0, 1])

        terminal = _candidates(
            [[(111, -0.25), (112, -0.25)], [(121, float("-inf"))], [], [(211, -0.125)]]
        )
        logits = torch.zeros((_WIDTH, 256))
        logits[1].fill_(float("-inf"))
        self.assertIsNone(self._advance(terminal, logits))
        expected = (
            select_final_sequences(
                oracle,
                _oracle_inputs(terminal, _WIDTH),
                beam_width=_WIDTH,
                num_return_sequences=_WIDTH,
            )
            .items[0]
            .sequences
        )
        actual = self.state.final_sequences(BeamOutputOptions(_WIDTH, False, True, True))
        self.assertEqual(
            [seq.token_ids for seq in actual], [(20, 21, 211), (10, 11, 111), (10, 11, 112)]
        )
        self.assertEqual(
            [
                (seq.token_ids, seq.cumulative_logprob, seq.parent_beam_indices, seq.finish_reason)
                for seq in actual
            ],
            [
                (seq.token_ids, seq.cumulative_logprob, seq.parent_beam_indices, seq.finish_reason)
                for seq in expected
            ],
        )
        compact = self.state.final_sequences(BeamOutputOptions(1, False, False, False))
        self.assertEqual(len(compact), 1)
        self.assertEqual(compact[0].token_ids, actual[0].token_ids)
        self.assertIsNone(compact[0].cumulative_logprob)
        self.assertEqual(compact[0].parent_beam_indices, ())

    def test_typed_failures_keep_prefill_state_unadvanced(self) -> None:
        for poison in (float("inf"), float("nan")):
            with self.subTest(poison=poison):
                logits = torch.tensor([[0.0, poison]])
                failure = self._advance(_candidates([[]]), logits)
                assert failure is not None
                self.assertEqual((failure.code, failure.item_index), ("beam_device_error", _ITEM))
        all_negative_inf = torch.full((1, 2), float("-inf"))
        failure = self._advance(_candidates([[(1, float("-inf"))]]), all_negative_inf)
        assert failure is not None
        self.assertEqual((failure.code, failure.item_index), ("no_valid_beams", _ITEM))
        failure = self._advance(_candidates([[]]))
        assert failure is not None
        self.assertEqual((failure.code, failure.item_index), ("no_valid_beams", _ITEM))
        self.assertIsNone(self._advance(_candidates([[(1, 0.0)]])))


if __name__ == "__main__":
    unittest.main()
