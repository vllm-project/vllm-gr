# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare eager Beam state transitions and final ranking with the CPU oracle."""

from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_gr.constraints.backend import ConstraintBackend, ConstraintOutput
from vllm_gr.constraints.mlu_backend import MLUConstraintBackend
from vllm_gr.constraints.versioned_table import VersionedConstraintTable, current_backend
from vllm_gr.v1.beam.batch_contracts import BeamBatchFailure, BeamOutputOptions
from vllm_gr.v1.beam.cpu_reference import (
    BeamItemCandidates,
    normalize_constraint_candidates,
    select_final_sequences,
    select_initial_beams,
    select_next_beams,
)
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.worker.mlu.beam_state import MLUBeamState

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]

_WIDTH = 4
_ITEM = 0


def _candidates(rows: list[list[tuple[int, float]]], width: int = _WIDTH) -> ConstraintOutput:
    tokens = torch.zeros((len(rows), width), dtype=torch.int32)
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

    def test_admitted_trie_is_carried_across_active_prefixes_and_padded_rows(self) -> None:
        state = MLUBeamState(
            device=torch.device("cpu"), beam_width=_WIDTH, temperature=0.0, trie_id=2
        )
        backend = Mock(spec=MLUConstraintBackend)
        table = VersionedConstraintTable(backend, loader=Mock())
        self.assertEqual(state.active_prefixes.shape, (1, 0))
        for entries, expected in (
            ([[(10, 0.0), (20, -1.0)]], [[10], [20]]),
            ([[(11, 0.0)], [(21, 0.0)], [], []], [[10, 11], [20, 21]]),
            ([[(12, 0.0)], [(22, 0.0)], [], []], [[10, 11, 12], [20, 21, 22]]),
        ):
            backend.select_admitted.return_value = _candidates(entries)
            rows = len(entries)
            self.assertIsNone(
                state.advance(torch.zeros(rows, 256), current_backend(table), item_index=_ITEM)
            )
            self.assertEqual(state.active_prefixes.tolist(), expected)
            trie_ids = backend.select_admitted.call_args.args[1].trie_ids
            torch.testing.assert_close(trie_ids, torch.full((rows,), 2, dtype=torch.int32))
        self.assertEqual(backend.select_admitted.call_count, 3)
        backend.select.assert_not_called()

    def test_atomic_batch_matches_serial_state_and_keeps_parent_ids_local(self) -> None:
        for batch_size in (2, 4):
            with self.subTest(batch_size=batch_size):
                device = torch.device("cpu")
                trie_ids = tuple(range(batch_size))
                batch = MLUBeamState(
                    device=device,
                    beam_width=_WIDTH,
                    temperature=0,
                    batch_size=batch_size,
                    trie_id=trie_ids,
                )
                serial = [
                    MLUBeamState(device=device, beam_width=_WIDTH, temperature=0, trie_id=trie_id)
                    for trie_id in trie_ids
                ]
                backend = Mock(spec=MLUConstraintBackend)
                serial_backend = Mock(spec=MLUConstraintBackend)
                for step in range(3):
                    rows_per_item = _WIDTH if step else 1
                    groups = []
                    for index, state in enumerate(serial):
                        offset = 10 * index + 2 * step
                        entries = [[(offset + 1, -0.125), (offset + 2, -0.25)]]
                        if step:
                            entries += [[(offset + 3, -0.125)], [], []]
                        groups.extend(entries)
                        serial_backend.select_admitted.return_value = _candidates(entries)
                        self.assertIsNone(
                            state.advance(
                                torch.zeros(rows_per_item, 128), serial_backend, item_index=index
                            )
                        )
                    logits = torch.zeros(batch_size * rows_per_item, 128)
                    backend.select_admitted.return_value = _candidates(groups)
                    if step == 1:
                        before = batch.input_ids.clone()
                        logits[rows_per_item, 0] = float("inf")
                        failure = batch.advance(logits, backend, item_index=0)
                        assert failure is not None
                        self.assertEqual(
                            (failure.code, failure.item_index), ("beam_device_error", 1)
                        )
                        torch.testing.assert_close(batch.input_ids, before)
                        logits[rows_per_item, 0] = 0
                    self.assertIsNone(batch.advance(logits, backend, item_index=0))
                    metadata = backend.select_admitted.call_args.args[1]
                    self.assertEqual(
                        metadata.trie_ids.tolist(),
                        [index for index in trie_ids for _ in range(rows_per_item)],
                    )
                    for name in ("input_ids", "parent_ids", "active_mask"):
                        torch.testing.assert_close(
                            getattr(batch, name),
                            torch.cat([getattr(state, name) for state in serial]),
                        )
                options = BeamOutputOptions(_WIDTH, False, True, True)
                for index, state in enumerate(serial):
                    self.assertEqual(
                        batch.final_sequences(options, item_index=index),
                        state.final_sequences(options),
                    )

    def test_dynamic_stage_geometry_keeps_request_local_parents(self) -> None:
        state = MLUBeamState(
            device=torch.device("cpu"), beam_width=_WIDTH, temperature=0.0, batch_size=2
        )
        backend = Mock(spec=ConstraintBackend)

        def view(step: int) -> BeamBatchExecutionView:
            return BeamBatchExecutionView(
                session_id="dynamic",
                dispatch_id=step,
                stage_index=step,
                kind="decode" if step else "prefill",
                decode_step=step - 1 if step else None,
                owner_generation=0,
                request_ids=("first", "second"),
                num_prompt_tokens_by_request=(3, 5),
                beam_width=_WIDTH,
                produces_output=True,
                dynamic_beam_widths=(2, 1, 4),
                per_parent_beam_widths=(2, 1, 4),
            )

        backend.select.return_value = _candidates(
            [[(10, -0.2), (11, -0.5)], [(20, -0.1), (21, -0.4)]], width=2
        )
        self.assertIsNone(
            state.advance(torch.zeros(2, 64), backend, item_index=0, execution=view(0))
        )
        self.assertEqual(state.active_counts, (2, 2))
        self.assertEqual(state.input_ids.tolist(), [10, 11, 0, 0, 20, 21, 0, 0])

        backend.select.return_value = _candidates(
            [[(30, -1.0)], [(31, -0.01)], [(40, -0.01)], [(41, -1.0)]], width=1
        )
        # The forward still emits W=4 logits per request. Exclude unused rows,
        # even when they have malformed contents, before candidate selection.
        logits = torch.full((8, 64), float("nan"))
        logits[[0, 1, 4, 5]] = 0.0
        self.assertIsNone(state.advance(logits, backend, item_index=0, execution=view(1)))
        metadata = backend.select.call_args.args[1]
        self.assertEqual(metadata.top_k, 1)
        self.assertEqual(metadata.prefix_token_ids[:, 0].tolist(), [10, 11, 20, 21])
        self.assertEqual(state.active_counts, (1, 1))
        self.assertEqual(state.parent_ids.tolist(), [1, 0, 0, 0, 0, 0, 0, 0])

        backend.select.return_value = _candidates(
            [
                [(50, -0.125), (51, -0.25), (52, -0.5), (53, -1.0)],
                [(60, -0.125), (61, -0.25), (62, -0.5), (63, -1.0)],
            ]
        )
        # Decode can also supply only the scheduled request-major rows.
        self.assertIsNone(
            state.advance(torch.zeros(2, 64), backend, item_index=0, execution=view(2))
        )
        options = BeamOutputOptions(_WIDTH, False, True, True)
        for item, prefix, choices in ((0, (11, 31), range(50, 54)), (1, (20, 40), range(60, 64))):
            sequences = state.final_sequences(options, item_index=item)
            self.assertEqual([seq.token_ids for seq in sequences], [(*prefix, t) for t in choices])
            self.assertEqual(
                [seq.parent_beam_indices for seq in sequences],
                [(0, 1 if item == 0 else 0, 0)] * _WIDTH,
            )

    def test_unconstrained_selection_uses_full_vocabulary_scores(self) -> None:
        logits = torch.tensor([[1, 6, 6, 5, float("-inf")]], dtype=torch.bfloat16)
        logprob = float(torch.log_softmax(logits.float()[0] / 0.5, dim=0)[1])
        for steps in (1, 2, 3):
            with self.subTest(steps=steps):
                state = MLUBeamState(
                    device=torch.device("cpu"), beam_width=2, temperature=0.5, steps=steps
                )
                self.assertIsNone(state.advance(logits, None, item_index=0))
                self.assertEqual(state.input_ids.tolist(), [1, 2])
                for _ in range(steps - 1):
                    self.assertIsNone(state.advance(logits.expand(2, -1), None, item_index=0))
                sequences = state.final_sequences(BeamOutputOptions(2, False, True, True))
                self.assertEqual(
                    [seq.token_ids for seq in sequences],
                    [(1,) * (steps - 1) + (token,) for token in (1, 2)],
                )
                for seq in sequences:
                    self.assertAlmostEqual(seq.cumulative_logprob, logprob * steps, places=6)


if __name__ == "__main__":
    unittest.main()
