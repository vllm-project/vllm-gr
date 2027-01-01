# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run both sides of the vocabulary exchange against a gathered reference."""

import math
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch

from tests.v1.beam.test_dynamic_beam import context
from vllm_gr.constraints.backend import ConstraintOutput
from vllm_gr.v1.beam.distributed_topk import distributed_topk
from vllm_gr.v1.beam.dynamic_width import DynamicBeamState

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


def _run_shards(
    logits: torch.Tensor,
    ids: torch.Tensor,
    split: int,
    k: int,
    temperatures: torch.Tensor,
    eligible: torch.Tensor | None = None,
) -> list[ConstraintOutput]:
    rows, width = logits.shape
    barrier = Barrier(2, timeout=10)
    slots = [torch.empty(0), torch.empty(0)]

    def select(rank: int) -> ConstraintOutput:
        class Group:
            def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
                assert tensor.is_contiguous() and tensor.numel() <= rows * (k + 1)
                slots[rank] = tensor
                barrier.wait()
                result = torch.cat(slots, dim=dim)
                barrier.wait()
                return result

        part = slice(0, split) if rank == 0 else slice(split, width)
        return distributed_topk(
            logits[:, part],
            ids[part],
            temperatures,
            k,
            group=Group(),
            eligible=None if eligible is None else eligible[:, part],
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(select, (0, 1)))


def _compare(
    logits: torch.Tensor,
    split: int,
    k: int,
    temperatures: torch.Tensor,
    eligible: torch.Tensor | None = None,
) -> None:
    # Sparse IDs above the exact integer range of FP32 catch lossy packing.
    ids = torch.arange(logits.shape[1]) * 3 + 16_777_217
    outputs = _run_shards(logits, ids, split, k, temperatures, eligible)

    values = logits.double()
    if eligible is None:
        eligible = torch.isfinite(values)
        values.masked_fill_(~eligible, -torch.inf)
    temp = temperatures.double().reshape(-1, 1) if temperatures.numel() else torch.ones(1)
    logprobs = (values / torch.where(temp == 0, 1.0, temp)).log_softmax(dim=1)
    logprobs[values.amax(1) == -torch.inf] = -torch.inf
    # Rank only legal columns. A legal -inf still beats structural padding.
    order = torch.zeros((len(values), k), dtype=torch.long)
    valid = torch.zeros_like(order, dtype=torch.bool)
    for row, mask in enumerate(eligible):
        columns = mask.nonzero().flatten()
        scores = values[row, columns]
        scores = scores.masked_fill(scores.isnan(), -torch.inf)
        winners = columns[scores.argsort(descending=True, stable=True)[:k]]
        order[row, : len(winners)] = winners
        valid[row, : len(winners)] = True
    expected_ids = ids[order].int()
    expected_scores = logprobs.gather(1, order).float()
    for output in outputs:
        torch.testing.assert_close(output.valid_mask, valid)
        torch.testing.assert_close(output.token_ids, expected_ids.masked_fill(~valid, 0))
        torch.testing.assert_close(
            output.logprobs,
            expected_scores.masked_fill(~valid, -torch.inf),
            atol=2e-6,
            rtol=1e-6,
            equal_nan=True,
        )


def test_mixed_tries_share_the_scoring_window() -> None:
    logits = torch.tensor(
        [[6] * 7, [9, 8, 2, 1, 3, 4, 5], [1, 3, 5, 8, 2, 9, 4], [7, 2, 5, 6, 8, 6, 8]],
        dtype=torch.bfloat16,
    )
    eligible = torch.tensor(
        [[1, 0, 1, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0, 0], [0] * 7],
        dtype=torch.bool,
    )
    _compare(logits, 3, 3, torch.tensor([0.0, 0.5, 2.0, 1.0]), eligible)


def test_empty_shard_and_nonfinite_rows() -> None:
    logits = torch.tensor([[torch.inf, -2, torch.nan], [-torch.inf, torch.nan, torch.inf]])
    _compare(logits, 0, 5, torch.empty(0))


def test_cutoff_ties_across_tiles_and_ranks() -> None:
    logits = torch.zeros((1, 4120))
    logits[0, 4094:] = 1
    logits[0, -1] = 2
    _compare(logits, 4099, 7, torch.tensor([1.5]))


@pytest.mark.parametrize("split", [2, 3])  # type: ignore[misc]
def test_legal_nan_loses_to_finite_token_but_poisons_window(split: int) -> None:
    logits = torch.tensor([[0.0, 0.0, 1.0, 0.0, torch.nan, 0.0]])
    legal = torch.tensor([[False, False, True, False, True, False]])
    for output in _run_shards(logits, torch.arange(6), split, 1, torch.ones(1), legal):
        assert output.token_ids.item() == 2
        assert output.valid_mask.item()
        assert output.logprobs.isnan().item()


@pytest.mark.parametrize(  # type: ignore[misc]
    "rows", [1, pytest.param(4096, marks=pytest.mark.slow)]
)
def test_small_tile_masses_survive_a_dominant_token(rows: int) -> None:
    width = 151_936
    row = torch.full((1, width), -23.625, dtype=torch.bfloat16)
    row[0, 0] = 0
    # Both tile sizes share the same FP64 reference without a dense FP64 batch.
    expected = torch.full((rows, 1), -math.log1p((width - 1) * math.exp(-23.625)))
    logits = row.expand(rows, -1)
    for output in _run_shards(logits, torch.arange(width), width // 2, 1, torch.ones(1)):
        assert output.valid_mask.all() and output.token_ids.eq(0).all()
        torch.testing.assert_close(output.logprobs, expected, atol=2e-6, rtol=1e-6)


@pytest.mark.parametrize(  # type: ignore[misc]
    "width,low,peak", [(393_216, -25.0, 0.0), (8190, -14.0, 0.4453125)]
)
def test_peak_position_does_not_reverse_parent_scores(width: int, low: float, peak: float) -> None:
    logits = torch.full((2, width), low, dtype=torch.bfloat16)
    logits[0, -1] = logits[1, 0] = peak
    expected = torch.full((2, 1), -math.log1p((width - 1) * math.exp(low - peak)))
    ids = torch.arange(1, width + 1)
    prefix = torch.tensor([[2, 3]], dtype=torch.int32)
    parents = torch.tensor([[-1.0, -1.000001]])
    legal = logits > 0 if peak > 0 else None
    for output in _run_shards(logits, ids, width // 2, 1, torch.ones(1), legal):
        assert output.token_ids.flatten().tolist() == [width, 1]
        state = DynamicBeamState(context(1, "cpu"), batch_size=1, max_decode_steps=2)
        state.initialize(ConstraintOutput(prefix, parents, prefix > 0), 2)
        result = state.select(output, 2, 1, 1, is_last=True)
        assert result["out_sequence"].tolist() == [[[2, width]]]
        torch.testing.assert_close(output.logprobs, expected, atol=2e-6, rtol=1e-6)


def test_table_eligibility_is_independent_of_nonfinite_scores() -> None:
    _compare(torch.tensor([[0.0, -torch.inf]]), 1, 1, torch.ones(1), torch.tensor([[False, True]]))
    values = torch.tensor([[-torch.inf, -torch.inf], [torch.inf, 1.0], [torch.nan, 1.0]])
    legal = torch.tensor([[False, True]] * 3)
    for result in _run_shards(values, torch.tensor([0, 2]), 1, 2, torch.ones(1), legal):
        assert result.token_ids.tolist() == [[2, 0]] * 3
        assert result.valid_mask.tolist() == [[True, False]] * 3
        assert result.logprobs[0, 0] == -torch.inf
        assert result.logprobs[1:, 0].isnan().all()
