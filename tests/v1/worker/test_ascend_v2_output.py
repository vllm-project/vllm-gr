# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU coverage of the Ascend V2 terminal wire result."""

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.v1.beam.batch_contracts import BeamOutputOptions
from vllm_gr.v1.worker.npu.v2.async_output import format_terminal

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
