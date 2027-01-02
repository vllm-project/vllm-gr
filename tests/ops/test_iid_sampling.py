# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"

import pytest
import torch

from vllm_gr.ops.cuda.iid_sampling import search_parent_cdfs
from vllm_gr.ops.iid_sampling import draw_children, sanitize_logits

pytestmark = pytest.mark.cpu_test


@pytest.mark.l1
def test_cdf_shape_validation_before_launch() -> None:
    parents = torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match="nonempty matrix"):
        search_parent_cdfs(torch.empty(2, 0), parents, torch.rand(2))
    with pytest.raises(ValueError, match="one uniform"):
        search_parent_cdfs(torch.ones(2, 1), parents, torch.rand(1))


@pytest.mark.l2
@pytest.mark.gpu_test
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("width", [1, 7, 128, 1249])
def test_indexed_cuda_cdf_matches_reference(width: int) -> None:
    generator = torch.Generator().manual_seed(246)
    probs = torch.rand((5, width), generator=generator)
    if width > 1:
        probs[:, 0] = 0
    cdf = probs.cumsum(1)
    cdf /= cdf[:, -1:].clone()
    parents = torch.arange(317) % 5
    uniforms = torch.rand(317, generator=generator)
    uniforms[:3] = torch.tensor([0, cdf[1, width // 2] if width > 1 else 0.5, 1 - 2**-24])
    expected = torch.searchsorted(cdf[parents], uniforms[:, None], right=True).flatten()
    actual = search_parent_cdfs(cdf.cuda(), parents.cuda(), uniforms.cuda())
    assert actual.cpu().tolist() == expected.tolist()


@pytest.mark.l2
@pytest.mark.gpu_test
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_indexed_cuda_cdf_accepts_strided_views() -> None:
    cdf = torch.tensor([[0.2, 0.8], [0.5, 0.9], [1.0, 1.0]], device="cuda").T
    parents = torch.tensor([0, 0, 1, 0, 0, 0], device="cuda")[::2]
    uniforms = torch.tensor([0.5, 0.0, 0.5, 0.0, 0.25, 0.0], device="cuda")[::2]
    assert search_parent_cdfs(cdf, parents, uniforms).tolist() == [2, 0, 1]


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


def _check_filtered_distribution(device: torch.device) -> None:
    # Both histories have the same token IDs but opposite preferences for 2 and 3.
    # T=0.5 squares the weights. The top two carry 25/30 of the mass before
    # top-k and 25/29 after it. Only filtering by k first clears the 0.85 cutoff.
    weights = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 4.0, 3.0]], device=device)
    ids = torch.arange(4, device=device).expand(2, -1)
    sizes = (65536, 32768)
    draws = torch.tensor(sizes, device=device)
    parents, tokens, counts, logprobs = draw_children(
        ids,
        weights.log(),
        draws,
        total=sum(sizes),
        temperature=0.5,
        top_k=3,
        top_p=0.85,
        generator=torch.Generator(device=device).manual_seed(43),
    )
    expected = torch.tensor([[0, 0, 9, 16], [0, 0, 16, 9]], device=device) / 25
    observed = torch.zeros_like(ids)
    observed[parents, tokens] = counts
    assert torch.equal(observed.sum(1), draws)
    assert torch.equal(observed > 0, expected > 0)
    torch.testing.assert_close(logprobs.exp(), expected[parents, tokens])
    torch.testing.assert_close(observed / draws[:, None], expected, atol=0.02, rtol=0)


@pytest.mark.l1
def test_filtered_distribution_per_history() -> None:
    _check_filtered_distribution(torch.device("cpu"))


@pytest.mark.l2
@pytest.mark.gpu_test
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_filtered_distribution_per_history() -> None:
    _check_filtered_distribution(torch.device("cuda"))


_DEFAULT_DTYPES = [torch.float32, torch.float16, torch.bfloat16, torch.float64]


def _check_fp32_draws(device: torch.device, default_dtype: torch.dtype, n: int) -> None:
    # For equal probabilities over a power of two, each FP32 interval is exact.
    ids = torch.arange(4096, device=device).reshape(1, -1)
    scores = torch.zeros(ids.shape, dtype=torch.float32, device=device)
    generator = torch.Generator(device=device)
    uniforms = torch.rand(
        n, generator=generator.manual_seed(123), dtype=torch.float32, device=device
    )
    expected, multiplicities = (uniforms * 4096).long().unique(return_counts=True)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default_dtype)
        _, tokens, counts, logprobs = draw_children(
            ids,
            scores,
            torch.tensor([n], device=device),
            n,
            1.0,
            0,
            1.0,
            generator.manual_seed(123),
        )
    finally:
        torch.set_default_dtype(previous)
    assert torch.equal(tokens, expected)
    assert torch.equal(counts, multiplicities)
    assert logprobs.dtype == torch.float32


@pytest.mark.l1
@pytest.mark.parametrize("default_dtype", _DEFAULT_DTYPES)
def test_iid_draws_use_fp32_uniforms(default_dtype: torch.dtype) -> None:
    _check_fp32_draws(torch.device("cpu"), default_dtype, 1000)


@pytest.mark.l2
@pytest.mark.gpu_test
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("default_dtype", _DEFAULT_DTYPES)
def test_cuda_draws_use_fp32_uniforms(default_dtype: torch.dtype) -> None:
    _check_fp32_draws(torch.device("cuda"), default_dtype, 100000)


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


@pytest.mark.l1
def test_seed_and_single_draw() -> None:
    args = ([[1.0, 3.0]], [[4, 7]], [1])
    lhs = draw(*args)
    rhs = draw(*args)
    assert all(torch.equal(a, b) for a, b in zip(lhs, rhs, strict=True))
    assert lhs[2].tolist() == [1]


@pytest.mark.l1
@pytest.mark.parametrize("temperature", [0.0, 1e-48, float("inf"), float("nan")])
def test_invalid_temperatures_are_rejected_before_sampling(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        draw([[1.0, 1.0]], [[1, 3]], [2], temperature=temperature)


@pytest.mark.l1
def test_small_temperature_keeps_finite_probabilities() -> None:
    _, tokens, counts, logprobs = draw(
        [[1.0, 256.0]], [[3, 4]], [8], temperature=torch.finfo(torch.float32).tiny
    )
    assert tokens.tolist() == [4] and counts.tolist() == [8]
    assert logprobs.tolist() == [0.0]


@pytest.mark.l1
def test_sanitize_logits_reports_each_invalid_row_without_mutating_input() -> None:
    raw = torch.tensor(
        [[-torch.inf, 1.0], [-torch.inf, -torch.inf], [1.0, torch.nan], [torch.inf, 0.0]]
    )
    safe, bad = sanitize_logits(raw)
    assert bad.tolist() == [False, True, True, True]
    assert torch.equal(safe[0], raw[0])
    assert safe[1:].tolist() == [[0.0, -torch.inf]] * 3
    assert torch.isnan(raw[2, 1])
    assert safe.softmax(1).isfinite().all()


@pytest.mark.l1
def test_coalescing_only_changes_the_representation_of_a_draw() -> None:
    ids = torch.tensor([[1, 3], [1, 4]])
    scores = torch.tensor([[0.0, 0.0], [0.0, -torch.inf]])
    counts = torch.tensor([28, 128])
    gen = torch.Generator()
    parent, token, count, score = draw_children(
        ids, scores, counts, 156, 1.0, 0, 1.0, gen.manual_seed(7)
    )
    p, t, n, s = draw_children(
        ids, scores, counts, 156, 1.0, 0, 1.0, gen.manual_seed(7), coalesce=False
    )
    assert n.tolist() == [1] * 156
    assert parent.tolist() == [0, 0, 1] and token.tolist() == [1, 3, 1]
    assert count[2] == 128
    for i in range(len(count)):
        matches = (p == parent[i]) & (t == token[i])
        assert matches.sum() == count[i]
        assert (s[matches] == score[i]).all()
