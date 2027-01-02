# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"

import pytest
import torch

from vllm_gr.ops.cuda.iid_sampling import search_parent_cdfs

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
