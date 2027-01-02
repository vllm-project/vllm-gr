# mypy: disable-error-code="misc"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm_gr.v1.beam.iid_options import (
    IID_EXTRA_ARG,
    IIDSamplingOptions,
    batch_iid_options,
)
from vllm_gr.v1.worker.cuda.gpu_iid_sampling import draw_children


def draw(
    weights: list[list[float]],
    ids: list[list[int]],
    counts: list[int],
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    parents, tokens, child_counts, logprobs = draw_children(
        torch.tensor(ids),
        torch.tensor(weights).log(),
        torch.tensor(counts),
        sum(counts),
        temperature,
        top_k,
        top_p,
        torch.Generator().manual_seed(19),
    )
    return parents, tokens, child_counts, logprobs


@pytest.mark.cpu_test
@pytest.mark.l1
def test_parent_multiplicities_generate_independent_conditional_draws() -> None:
    parents, tokens, counts, logprobs = draw(
        [[1.0, 3.0], [3.0, 1.0]], [[1, 2], [1, 3]], [80000, 20000]
    )
    observed = {
        (p, t): (n, lp)
        for p, t, n, lp in zip(
            parents.tolist(), tokens.tolist(), counts.tolist(), logprobs.exp().tolist(), strict=True
        )
    }
    assert set(observed) == {(0, 1), (0, 2), (1, 1), (1, 3)}
    for parent, token, n, p in [
        (0, 1, 80000, 0.25),
        (0, 2, 80000, 0.75),
        (1, 1, 20000, 0.75),
        (1, 3, 20000, 0.25),
    ]:
        count, prob = observed[parent, token]
        assert count / n == pytest.approx(p, abs=0.012)
        assert prob == pytest.approx(p)
    assert counts.sum().item() == 100000


@pytest.mark.cpu_test
@pytest.mark.l1
@pytest.mark.parametrize(
    "default_dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_iid_draws_use_fp32_uniforms(default_dtype: torch.dtype) -> None:
    # For equal probabilities over a power of two, the FP32 quantiles are exact.
    ids = torch.arange(4096).reshape(1, -1)
    scores = torch.zeros(ids.shape, dtype=torch.float32)
    uniforms = torch.rand(1000, generator=torch.Generator().manual_seed(123), dtype=torch.float32)
    expected, multiplicities = (uniforms * 4096).long().unique(return_counts=True)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default_dtype)
        _, tokens, counts, _ = draw_children(
            ids, scores, torch.tensor([1000]), 1000, 1.0, 0, 1.0, torch.Generator().manual_seed(123)
        )
    finally:
        torch.set_default_dtype(previous)
    assert torch.equal(tokens, expected)
    assert torch.equal(counts, multiplicities)


@pytest.mark.cpu_test
@pytest.mark.l1
def test_top_k_then_nucleus_renormalizes_and_keeps_boundary_ties() -> None:
    _, tokens, counts, _ = draw(
        [[1.0, 2.0, 2.0, 5.0, 0.0]], [[0, 1, 2, 3, 9]], [20000], top_k=2, top_p=1.0
    )
    assert set(tokens.tolist()) == {1, 2, 3}
    _, tokens, counts, _ = draw(
        [[1.0, 2.0, 2.0, 5.0, 0.0]], [[0, 1, 2, 3, 9]], [20000], temperature=0.6, top_k=2, top_p=0.6
    )
    assert tokens.tolist() == [3] and counts.tolist() == [20000]


@pytest.mark.cpu_test
@pytest.mark.l1
def test_seed_and_single_draw() -> None:
    args = ([[1.0, 3.0]], [[4, 7]], [1])
    lhs = draw(*args)
    rhs = draw(*args)
    assert all(torch.equal(a, b) for a, b in zip(lhs, rhs, strict=True))
    assert lhs[2].tolist() == [1]


def _batch_options(*payloads: object) -> IIDSamplingOptions | None:
    items = []
    for payload in payloads:
        extra = {} if payload == "beam" else {IID_EXTRA_ARG: payload}
        params = SimpleNamespace(extra_args=extra)
        items.append(SimpleNamespace(request=SimpleNamespace(sampling_params=params)))
    return batch_iid_options(SimpleNamespace(items=items), 2)


@pytest.mark.cpu_test
@pytest.mark.l1
@pytest.mark.parametrize(
    "bad",
    [
        None,
        1,
        "12345",
        {},
        (),
        (2, 0, 1, 7),
        (True, 1, 0, 1, 7),
        (3, 1, 0, 1, 7),
        (2, True, 0, 1, 7),
        (2, float("nan"), 0, 1, 7),
        (2, 0, 0, 1, 7),
        (2, 1e-50, 0, 1, 7),
        (2, float("inf"), 0, 1, 7),
        (2, 1, False, 1, 7),
        (2, 1, -2, 1, 7),
        (2, 1, 0, True, 7),
        (2, 1, 0, float("nan"), 7),
        (2, 1, 0, 1, False),
        (2, 1, 0, 1, 2**63),
    ],
)
def test_iid_worker_rejects_malformed_options(bad: object) -> None:
    with pytest.raises(ValueError):
        _batch_options(bad)


@pytest.mark.cpu_test
@pytest.mark.l1
def test_iid_worker_validates_all_members_after_serialization() -> None:
    options = IIDSamplingOptions(num_samples=2, temperature=0.001, top_k=-1, top_p=1.0, seed=7)
    raw = options.to_wire()
    assert raw == (2, 0.001, -1, 1.0, 7)
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(raw))
    assert _batch_options("beam", "beam") is None
    assert _batch_options(raw, decoded) == options
    for other in ("beam", (2, 0.001, -1, 1.0, 8)):
        with pytest.raises(ValueError, match="identical"):
            _batch_options(raw, other)
        with pytest.raises(ValueError, match="identical"):
            _batch_options(other, raw)
    with pytest.raises(ValueError, match="top_p"):
        _batch_options(raw, (2, 0.001, -1, True, 7))


@pytest.mark.cpu_test
@pytest.mark.l1
def test_small_temperature_keeps_finite_probabilities() -> None:
    _, tokens, counts, logprobs = draw(
        [[1.0, 256.0]], [[3, 4]], [8], temperature=torch.finfo(torch.float32).tiny
    )
    assert tokens.tolist() == [4] and counts.tolist() == [8]
    assert logprobs.tolist() == [0.0]
