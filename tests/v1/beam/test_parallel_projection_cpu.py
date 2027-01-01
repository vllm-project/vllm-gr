# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import math
from types import SimpleNamespace

import pytest
import torch

from vllm_gr.constraints.validity import shard_eligibility
from vllm_gr.v1.beam.distributed_topk import distributed_topk
from vllm_gr.v1.beam.parallel import LocalProjection

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_projection_excludes_padding_and_intersects_catalog_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    head = SimpleNamespace(
        shard_indices=SimpleNamespace(org_vocab_start_index=4, org_vocab_end_index=8),
        tp_size=2,
        tp_rank=1,
        num_added_embeddings=0,
        org_vocab_size=8,
        weight=torch.ones(4, 2),
        quant_method=SimpleNamespace(
            apply=lambda layer, hidden, bias=None: torch.tensor([[1.0, 4.0, 3.0, 99.0]])
        ),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.logits_processor.get_current_vllm_config",
        lambda: SimpleNamespace(model_config=None),
    )
    processor = LogitsProcessor(8)
    model = SimpleNamespace(lm_head=head, logits_processor=processor)
    model.compute_logits = Qwen3ForCausalLM.compute_logits.__get__(model)
    group = SimpleNamespace(world_size=2, rank_in_group=1)
    model.compute_logits_local = lambda hidden: hidden
    with pytest.raises(ValueError, match="compute_logits_local"):
        LocalProjection(model, group, vocab_size=7)
    model.compute_logits_local = Qwen3ForCausalLM.compute_logits_local.__get__(model)
    projection = LocalProjection(model, group, vocab_size=7)
    shard = projection.shard
    assert shard.sparse(torch.tensor([1, 4, 6, 7])).tolist() == [4, 6]
    logits = projection.project(torch.ones(1, 2))
    assert logits.tolist() == [[1.0, 4.0, 3.0]]
    assert shard.token_ids.tolist() == [4, 5, 6]
    for offset, size, expected in [(0, 4, []), (3, 3, [4, 5]), (5, 3, [5, 6]), (7, 1, [])]:
        local, ids = shard.window(logits, offset, size)
        assert ids.tolist() == expected
        assert local.tolist() == [[logits[0, token - 4].item() for token in expected]]


@pytest.mark.parametrize(  # type: ignore[misc]
    "step,expected",
    [
        (0, [[1, 5], [1], [1], [1, 5], [1]]),
        (1, [[2], [2, 5], [2, 5], [2], []]),
        (2, [[5], [7], [], [1], []]),
    ],
)
def test_sparse_shard_uses_parent_trie_and_shared_normalizer(
    step: int, expected: list[list[int]]
) -> None:
    # Trie 0 has 1->2->{3,5}, 1->6->7 and 5->2->1. Trie 1 has 1->2->7 and 1->5->2.
    tables = (
        torch.tensor([1, 5, 1], dtype=torch.int32),
        torch.tensor([0, 0, 2, 2, 2, 2, 3, 3, 3, 3, 5, 5, 5, 5, 5, 5, 5], dtype=torch.int32),
        torch.tensor([2, 6, 2, 2, 5], dtype=torch.int32),
        torch.tensor([10, 14, 42, 74, 77]),
        torch.tensor([0, 2, 3, 4, 5, 6], dtype=torch.int32),
        torch.tensor([3, 5, 7, 1, 7, 2], dtype=torch.int32),
    )
    ids = torch.tensor([1, 2, 5, 7])
    prefixes = torch.tensor([[1, 2, 0], [1, 2, 0], [1, 7, 0], [5, 2, 0], [-1, 2, 0]])
    mask = shard_eligibility(
        ids,
        prefixes,
        step,
        tables,
        vocab_size=8,
        max_degree=2,
        trie_ids=torch.tensor([0, 1, 1, 0, 1], dtype=torch.int32),
        root_offsets=torch.tensor([0, 2, 3], dtype=torch.int32),
    )
    assert [ids[row].tolist() for row in mask] == expected
    # Isolate the CSR-to-sampler boundary with one shard covering the entire stage.
    output = distributed_topk(
        torch.zeros(mask.shape),
        ids,
        torch.ones(1),
        2,
        group=SimpleNamespace(all_gather=lambda tensor, dim: tensor),
        eligible=mask,
    )
    rows = zip(output.token_ids, output.valid_mask, strict=True)
    assert [row[valid].tolist() for row, valid in rows] == expected
    scores = output.logprobs[output.valid_mask]
    torch.testing.assert_close(scores, torch.full_like(scores, -math.log(ids.numel())))
