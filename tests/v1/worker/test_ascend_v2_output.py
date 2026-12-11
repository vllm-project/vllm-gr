# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU coverage of the Ascend V2 terminal wire result."""

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.v1.beam.batch_contracts import BeamOutputOptions
from vllm_gr.v1.worker.npu.v2.async_output import format_terminal
from vllm_gr.v1.worker.npu.v2.beam_state import PackedSuffixKV, advance_beams

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_stop_aware_result_ranks_before_truncation_without_exposing_scores() -> None:
    metadata = SimpleNamespace(
        beam_params=SimpleNamespace(
            ignore_stop_tokens=False, stop_token_ids=(99,), length_penalty=1.0
        ),
        output_options=BeamOutputOptions(2, False, False, True),
        num_prompt_tokens_by_request=(1,),
        num_prompt_tokens=1,
        session_id="request",
    )
    tokens = torch.tensor([[[99, 2, 3], [4, 99, 6], [7, 8, 9]]], dtype=torch.int32)
    parents = torch.zeros_like(tokens)
    scores = torch.tensor([[[-2.5], [-3.1], [-3.0]]], dtype=torch.float32).view(torch.int32)
    validity = torch.ones_like(scores)
    payload = torch.cat((tokens, parents, scores, validity), dim=-1)

    result = format_terminal(payload, metadata, ("item",), 3)
    assert result.failure is None
    assert result.output is not None
    sequences = result.output.items[0].sequences
    assert isinstance(sequences, tuple)
    assert [sequence.token_ids for sequence in sequences] == [(7, 8, 9), (4,)]
    assert [sequence.finish_reason for sequence in sequences] == ["length", "stop"]
    assert [sequence.stop_token_id for sequence in sequences] == [None, 99]
    assert all(sequence.cumulative_logprob is None for sequence in sequences)
    assert sequences[1].parent_beam_indices == (0,)


def test_advance_and_reorder_follow_request_local_parents() -> None:
    tokens = torch.tensor([[10, 11], [20, 21]])
    scores = torch.tensor([[0.0, -1.0], [0.0, -1.0]])
    previous, _ = advance_beams(
        None,
        tokens,
        scores,
        torch.ones_like(tokens, dtype=torch.bool),
        batch_size=2,
        output_width=2,
    )
    candidates = torch.tensor([[30, 31, 32], [40, 41, 42], [50, 51, 52], [60, 61, 62]])
    scores = torch.tensor(
        [[-9.0, -8.0, -7.0], [-1.0, -2.0, -3.0], [-1.0, -2.0, -3.0], [-8.0, -9.0, -6.0]]
    )
    valid = torch.ones_like(candidates, dtype=torch.bool)
    valid[1, 0] = False
    current, parents = advance_beams(
        previous,
        candidates,
        scores,
        valid,
        batch_size=2,
        output_width=2,
    )
    assert parents.tolist() == [[1, 1], [0, 0]]
    assert current.sequences.tolist() == [[[11, 41], [11, 42]], [[20, 50], [20, 51]]]
    assert current.scores.tolist() == [[-3.0, -4.0], [-1.0, -2.0]]
    assert current.parent_history[..., -1].tolist() == parents.tolist()

    bank = PackedSuffixKV(("a", "b"), 2, 2, 1, 2, 1, device="cpu", dtype=torch.float32)
    bank.storage.copy_(torch.arange(bank.storage.numel()).view_as(bank.storage))
    original = bank.storage.clone()
    bank.reorder_to(bank, parents, bank.new_scratch())
    torch.testing.assert_close(bank.storage[:, :, 0, 0], original[:, :, 0, 1])
    torch.testing.assert_close(bank.storage[:, :, 0, 1], original[:, :, 0, 1])
    torch.testing.assert_close(bank.storage[:, :, 1, 0], original[:, :, 1, 0])
    torch.testing.assert_close(bank.storage[:, :, 1, 1], original[:, :, 1, 0])


def test_one_step_terminal_excludes_invalid_candidates_per_request() -> None:
    metadata = SimpleNamespace(
        beam_params=SimpleNamespace(ignore_stop_tokens=True, stop_token_ids=()),
        output_options=BeamOutputOptions(2, True, True, False),
        num_prompt_tokens_by_request=(1, 2),
        session_id="batch",
    )
    tokens = torch.tensor([[[8], [7], [6]], [[5], [4], [3]]], dtype=torch.int32)
    scores = torch.tensor([[[-1.0], [-2.0], [-3.0]], [[-0.5], [-1.5], [-2.5]]])
    valid = torch.tensor([[[1], [0], [1]], [[0], [1], [0]]], dtype=torch.int32)
    payload = torch.cat((tokens, scores.view(torch.int32), valid), dim=-1)
    output = format_terminal(payload, metadata, ("a", "b"), 1).output
    assert output is not None
    assert [[seq.token_ids for seq in item.sequences] for item in output.items] == [
        [(8,), (6,)],
        [(4,)],
    ]
