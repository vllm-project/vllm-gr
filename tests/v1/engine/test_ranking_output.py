# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

from vllm_gr.v1.engine.ranking_output import make_ranking_prompt_logprobs

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_ranking_preserves_repeated_candidates_and_prompt_offset() -> None:
    native = pytest.importorskip("vllm.logprobs")
    ids = torch.tensor([7, 2, 7])
    scores = torch.tensor([[0.1], [-1.5], [0.5]], dtype=torch.float64)
    actual = make_ranking_prompt_logprobs(ids, scores)
    assert actual == [
        None,
        {7: native.Logprob(torch.tensor(0.1, dtype=torch.float32).item(), rank=0)},
        {2: native.Logprob(-1.5, rank=0)},
        {7: native.Logprob(0.5, rank=0)},
    ]


def test_ranking_rejects_misaligned_or_multicolumn_scores() -> None:
    ids = torch.tensor([7, 2], dtype=torch.int32)
    with pytest.raises(ValueError, match="one score"):
        make_ranking_prompt_logprobs(ids, torch.ones(1))
    with pytest.raises(ValueError, match="CPU ranking column"):
        make_ranking_prompt_logprobs(ids, torch.ones(1, 2))
    with pytest.raises(ValueError, match="CPU ranking column"):
        make_ranking_prompt_logprobs(ids, torch.empty(2, device="meta"))
    with pytest.raises(TypeError, match="candidate IDs"):
        make_ranking_prompt_logprobs(ids.float(), torch.ones(2))
