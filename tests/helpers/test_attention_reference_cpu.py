# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False
"""Hand-computed attention cases guard the independent kernel oracle."""

import math
from collections.abc import Iterator

import pytest
import torch

from tests.helpers.attention_reference import (
    dense_attention_reference,
    gather_paged_kv_reference,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_gqa_repeats_each_kv_head_and_returns_natural_log_lse() -> None:
    query = torch.zeros(1, 4, 1)
    key = torch.zeros(3, 2, 1)
    value = torch.tensor([[[2.0], [10.0]], [[4.0], [20.0]], [[6.0], [30.0]]])
    output, lse = dense_attention_reference(query, key, value, scale=1.0)
    torch.testing.assert_close(output, torch.tensor([[[4.0], [4.0], [20.0], [20.0]]]))
    torch.testing.assert_close(lse, torch.full((4, 1), math.log(3)))


def test_query_positions_heads_and_features_keep_distinct_scores() -> None:
    query = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[-1.0, 0.0], [0.0, -1.0]]])
    key = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 0.0]]])
    value = torch.tensor([1.0, 3.0, 7.0]).reshape(3, 1, 1)
    output, lse = dense_attention_reference(query, key, value, scale=1.0, causal=False)
    e = math.e
    expected = torch.tensor(
        [
            [(e + 10) / (e + 2), (8 + 3 * e) / (e + 2)],
            [(1 / e + 10) / (1 / e + 2), (8 + 3 / e) / (1 / e + 2)],
        ]
    )
    torch.testing.assert_close(output[..., 0], expected)
    torch.testing.assert_close(
        lse, torch.tensor([[math.log(e + 2), math.log(1 / e + 2)]]).expand(2, -1)
    )


def test_bottom_right_mask_zeroes_rows_before_the_first_key() -> None:
    output, lse = dense_attention_reference(
        torch.zeros(3, 1, 1),
        torch.zeros(2, 1, 1),
        torch.tensor([[[7.0]], [[11.0]]]),
        scale=1.0,
    )
    torch.testing.assert_close(output.flatten(), torch.tensor([0.0, 7.0, 9.0]))
    torch.testing.assert_close(lse, torch.tensor([[-float("inf"), 0.0, math.log(2)]]))


@pytest.mark.parametrize("causal", [False, True])
def test_rectangular_mask_keeps_the_cached_prefix(causal: bool) -> None:
    output, lse = dense_attention_reference(
        torch.zeros(2, 1, 1),
        torch.zeros(4, 1, 1),
        torch.tensor([1.0, 2.0, 3.0, 10.0]).reshape(4, 1, 1),
        scale=1.0,
        causal=causal,
    )
    torch.testing.assert_close(output.flatten(), torch.tensor([2.0 if causal else 4.0, 4.0]))
    torch.testing.assert_close(lse, torch.tensor([[math.log(3 if causal else 4), math.log(4)]]))


@pytest.mark.parametrize("soft_cap", [None, 0.0, 1.0])
def test_softcap_is_applied_after_scaling(soft_cap: float | None) -> None:
    output, lse = dense_attention_reference(
        torch.ones(1, 1, 1),
        torch.tensor([[[1.0]], [[-1.0]]]),
        torch.tensor([[[1.0]], [[0.0]]]),
        scale=2.0,
        soft_cap=soft_cap,
    )
    score = math.tanh(2.0) if soft_cap else 2.0
    expected = 1 / (1 + math.exp(-2 * score))
    torch.testing.assert_close(output, torch.tensor([[[expected]]]))
    torch.testing.assert_close(lse, torch.tensor([[math.log(math.exp(score) + math.exp(-score))]]))


def test_batch_rows_keep_their_own_values_and_accumulate_in_fp32() -> None:
    output, lse = dense_attention_reference(
        torch.zeros(2, 1, 2, 1, dtype=torch.float16),
        torch.zeros(2, 2, 1, 1, dtype=torch.float16),
        torch.tensor([1.0, 3.0, 10.0, 30.0], dtype=torch.float16).reshape(2, 2, 1, 1),
        scale=1.0,
    )
    assert output.dtype == lse.dtype == torch.float32
    torch.testing.assert_close(output.flatten(), torch.tensor([2.0, 2.0, 20.0, 20.0]))
    torch.testing.assert_close(lse, torch.full((2, 2, 1), math.log(2)))


@pytest.mark.parametrize("q_len,k_len", [(0, 3), (2, 0), (0, 0)])
@pytest.mark.parametrize("causal", [False, True])
def test_empty_sequences_preserve_output_and_lse_shapes(
    q_len: int, k_len: int, causal: bool
) -> None:
    output, lse = dense_attention_reference(
        torch.zeros(q_len, 4, 2),
        torch.zeros(k_len, 2, 2),
        torch.zeros(k_len, 2, 3),
        scale=1.0,
        causal=causal,
    )
    assert output.shape == (q_len, 4, 3)
    assert lse.shape == (4, q_len)
    assert torch.count_nonzero(output) == 0
    if k_len == 0:
        assert torch.isneginf(lse).all()


@pytest.mark.parametrize("seq_len", [0, 1, 3, 4])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_paged_gather_preserves_page_order_and_ignores_padding(
    seq_len: int, index_dtype: torch.dtype
) -> None:
    cache = torch.arange(6, dtype=torch.float16).reshape(3, 2, 1, 1)
    table = torch.tensor([2, 0, -1], dtype=index_dtype)
    output = gather_paged_kv_reference(cache, table, seq_len)
    expected = torch.tensor([4.0, 5.0, 0.0, 1.0], dtype=cache.dtype)[:seq_len]
    torch.testing.assert_close(output, expected.reshape(seq_len, 1, 1))


def test_nonzero_gqa_keys_preserve_consecutive_head_groups() -> None:
    query = torch.ones(1, 4, 1)
    key = torch.tensor([[[2.0], [-2.0]], [[-2.0], [2.0]]])
    value = torch.tensor([[[1.0], [10.0]], [[5.0], [30.0]]])
    output, lse = dense_attention_reference(query, key, value, scale=1, causal=False)
    weight = math.exp(4) / (math.exp(4) + 1)
    expected = torch.tensor(
        [1 * weight + 5 * (1 - weight)] * 2 + [10 * (1 - weight) + 30 * weight] * 2
    )
    torch.testing.assert_close(output.flatten(), expected)
    torch.testing.assert_close(lse, torch.full((4, 1), math.log(math.exp(2) + math.exp(-2))))


@pytest.mark.parametrize("width", [1, 9, 17])
@pytest.mark.parametrize("step", [-1, 0, 2])
def test_chunked_short_suffix_matches_dense_and_bounds_beam_batch(
    monkeypatch: pytest.MonkeyPatch,
    width: int,
    step: int,
) -> None:
    from tests.helpers import attention_reference as ref

    rng = torch.Generator().manual_seed(410)
    query = torch.randn(width, 4, 2, generator=rng)
    key = torch.randn(3, width + 2, 2, 3, 2, generator=rng)
    value = torch.randn(3, width + 2, 2, 3, 2, generator=rng)
    pk, pv = (torch.randn(5, 2, 2, generator=rng) for _ in range(2))
    active = torch.arange(width) % 3 != 1
    extent = max(step + 1, 1)
    live = (active & (step >= 0))[:, None, None, None]
    k = torch.where(live, key[2, :width, :, :extent].transpose(1, 2), 0)
    v = torch.where(live, value[2, :width, :, :extent].transpose(1, 2), 0)
    expected, _ = dense_attention_reference(
        query[:, None],
        torch.cat((pk[None].expand(width, -1, -1, -1), k), 1),
        torch.cat((pv[None].expand(width, -1, -1, -1), v), 1),
        scale=2**-0.5,
        causal=False,
    )
    prefix, lse = dense_attention_reference(query, pk, pv, scale=2**-0.5, causal=False)
    original = ref.dense_attention_reference
    batches: list[int] = []

    def bounded(
        q: torch.Tensor, *args: torch.Tensor, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.ndim == 4:
            batches.append(q.shape[0])
            assert q.shape[0] <= 8
        return original(q, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ref, "dense_attention_reference", bounded)
    actual_prefix, actual_lse, actual = ref.short_suffix_attention_reference(
        query,
        key,
        value,
        pk,
        pv,
        step,
        active,
        slot=2,
    )
    torch.testing.assert_close(actual, expected[:, 0])
    torch.testing.assert_close(actual_prefix, prefix)
    torch.testing.assert_close(actual_lse, lse)
    assert batches == [min(8, width - start) for start in range(0, width, 8)]


@pytest.mark.parametrize("rows,tokens", [(1, 1), (8, 1), (9, 2), (19, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_segmented_reference_consumes_bounded_chunks_in_query_order(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    tokens: int,
    dtype: torch.dtype,
) -> None:
    from tests.helpers import attention_reference as ref

    rng = torch.Generator().manual_seed(13)
    query = torch.randn(rows * tokens, 4, 4, generator=rng).to(dtype)
    key = torch.randn(rows, tokens + 3, 2, 4, generator=rng).to(dtype)
    value = torch.randn(rows, tokens + 3, 2, 4, generator=rng).to(dtype)
    expected, _ = dense_attention_reference(
        query.reshape(rows, tokens, 4, 4),
        key,
        value,
        scale=0.5,
        soft_cap=3,
    )
    order = list(reversed(range(rows)))
    consumed = 0
    processed = 0
    batches: list[int] = []

    def segments() -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
        nonlocal consumed
        for row in order:
            consumed += 1
            assert consumed - processed <= 8, "histories consumed eagerly"
            yield row * tokens, tokens, key[row].clone(), value[row].clone()

    original = ref.dense_attention_reference

    def bounded(
        q: torch.Tensor, *args: torch.Tensor, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal processed
        assert q.shape[0] <= 8
        batches.append(q.shape[0])
        processed += q.shape[0]
        return original(q, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ref, "dense_attention_reference", bounded)
    actual = ref.segmented_attention_reference(query, segments(), scale=0.5, soft_cap=3)
    assert actual.dtype == dtype and actual.shape == query.shape
    torch.testing.assert_close(actual, expected.flatten(0, 1).to(dtype))
    assert consumed == processed == rows
    assert batches == [min(8, rows - start) for start in range(0, rows, 8)]
