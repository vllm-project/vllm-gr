# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.sid_stage_reference import masked_sid_topk
from vllm_gr.v1.worker.cuda.sid_stage_projection import (
    project_sid_stage,
    resolve_sid_stage_ranges,
    restore_sid_token_ids,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_cuda_sid_stage_ranges_prefers_explicit_ranges_and_infers_contiguous_ids() -> None:
    explicit = ((20, 23), (7, 8), (1, 4))
    assert resolve_sid_stage_ranges(None, 32, explicit) == explicit
    tokenizer = SimpleNamespace(
        get_vocab=lambda: {"<s_a_9>": 9, "<s_a_2>": 8, "<s_b_0>": 5, "<s_c_1>": 7}
    )
    assert resolve_sid_stage_ranges(tokenizer, 32, None) == ((8, 10), (5, 6), (7, 8))


def test_cuda_sid_stage_ranges_rejects_discrete_ids() -> None:
    tokenizer = SimpleNamespace(
        get_vocab=lambda: {"<s_a_0>": 8, "<s_a_1>": 10, "<s_b_0>": 5, "<s_c_0>": 7}
    )
    with pytest.raises(ValueError, match="contiguous"):
        resolve_sid_stage_ranges(tokenizer, 32, None)


@pytest.mark.parametrize("explicit", [True, False])  # type: ignore[misc]
def test_cuda_sid_stage_rejects_only_model_masks_that_overlap(explicit: bool) -> None:
    tokenizer = SimpleNamespace(
        get_vocab=lambda: {"<s_a_0>": 40, "<s_a_1>": 41, "<s_b_0>": 42, "<s_c_0>": 43}
    )
    ranges = ((40, 42),) if explicit else None
    with pytest.raises(ValueError, match=r"masked_token_ids.*40.*stage 1"):
        resolve_sid_stage_ranges(tokenizer, 44, ranges, masked_token_ids=[40])

    resolved = resolve_sid_stage_ranges(tokenizer, 44, ranges, masked_token_ids=[39])
    hidden = torch.ones((1, 1), dtype=torch.bfloat16)
    weight = torch.zeros((44, 1), dtype=torch.bfloat16)
    weight[40:42, 0] = torch.tensor([2, 1])
    scores = torch.log_softmax(project_sid_stage(hidden, weight, resolved[0]).float(), dim=-1)
    values, indices = scores.topk(1)
    ids = indices.int()
    restore_sid_token_ids(ids, torch.ones_like(ids, dtype=torch.bool), resolved[0][0])
    assert ids.tolist() == [[40]]
    torch.testing.assert_close(values, torch.tensor([[-0.31326166]]))


@pytest.mark.parametrize("explicit", [True, False])  # type: ignore[misc]
def test_cuda_sid_stage_respects_unpadded_vocab_size(
    monkeypatch: pytest.MonkeyPatch, explicit: bool
) -> None:
    pytest.importorskip("vllm")
    from vllm_gr.v1.worker.cuda import head_projection
    from vllm_gr.v1.worker.cuda.sid_stage_projection import validate_sid_stage_head

    weight = torch.zeros((128, 1), dtype=torch.bfloat16)
    weight[95:97, 0] = torch.tensor([1, 2])
    processor = SimpleNamespace(org_vocab_size=128)
    monkeypatch.setattr(head_projection, "eligible_head", lambda _: (weight, processor))
    worker = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: 96),
        parallel_config=SimpleNamespace(data_parallel_size=1),
    )
    logical_size = validate_sid_stage_head(worker)
    tokenizer_ids = {"<s_a_0>": 95, "<s_b_0>": 10, "<s_c_0>": 20}
    tokenizer = SimpleNamespace(get_vocab=lambda: tokenizer_ids)
    ranges = ((95, 96),) if explicit else None
    resolved = resolve_sid_stage_ranges(tokenizer, logical_size, ranges)
    hidden = torch.ones((1, 1), dtype=torch.bfloat16)
    scores = torch.log_softmax(project_sid_stage(hidden, weight, resolved[0]).float(), dim=-1)
    values, local = scores.topk(1)
    ids = local.int()
    restore_sid_token_ids(ids, torch.ones_like(ids, dtype=torch.bool), resolved[0][0])
    assert ids.tolist() == [[95]]
    assert values.tolist() == [[0.0]]

    tokenizer_ids["<s_a_1>"] = 96
    invalid = ((95, 97),) if explicit else None
    with pytest.raises(ValueError, match="vocabulary|invalid token ID"):
        resolve_sid_stage_ranges(tokenizer, logical_size, invalid)

    processor.org_vocab_size = 95
    with pytest.raises(ValueError, match="LM head.*logical vocabulary"):
        validate_sid_stage_head(worker)


@pytest.mark.parametrize("span", [(9, 13), (1, 7), (17, 23)])  # type: ignore[misc]
@pytest.mark.parametrize("top_k", [2, 5])  # type: ignore[misc]
def test_stage_scores_match_full_head_mask(span: tuple[int, int], top_k: int) -> None:
    hidden = torch.arange(1, 17, dtype=torch.bfloat16).reshape(2, 8)
    weight = torch.arange(192, dtype=torch.bfloat16).reshape(24, 8).div_(128)
    weight[0].fill_(100)
    start, end = span

    full_logits = torch.nn.functional.linear(hidden, weight)
    expected_ids, expected_scores, expected_valid = masked_sid_topk(
        full_logits, range(start, end), top_k
    )
    logits = project_sid_stage(hidden, weight, span).float()
    scores = torch.log_softmax(logits, dim=-1)
    scores = torch.nn.functional.pad(
        scores, (0, max(0, top_k - scores.shape[-1])), value=-torch.inf
    )
    values, indices = scores.topk(top_k)
    ids = indices.int()
    valid = torch.isfinite(values)
    restore_sid_token_ids(ids, valid, start)

    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(values, expected_scores)
    torch.testing.assert_close(valid, expected_valid)


def test_restore_sid_token_ids_preserves_padding() -> None:
    ids = torch.tensor([[2, 0, 0]], dtype=torch.int32)
    restore_sid_token_ids(ids, torch.tensor([[True, True, False]]), 11)
    assert ids.tolist() == [[13, 11, 0]]
