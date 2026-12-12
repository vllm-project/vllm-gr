# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Wide Flash selection must preserve the exact MCAP order, including ties."""

import pytest
import torch

from vllm_gr.ops.cuda import unconstrained_topk_mcap as mcap


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_flash_wide_capacity() -> None:
    assert mcap.flash_logits_rows(256, 8) == 256
    assert mcap.flash_logits_rows(256, 8, wide_vocab_size=176384) == 2048
    assert mcap.flash_logits_rows(128, 8, wide_vocab_size=176384) == 1024
    assert mcap.flash_logits_rows(256, 2, wide_vocab_size=176384) == 0
    assert mcap.flash_logits_rows(256, 8, wide_vocab_size=262144) == 1536
    assert mcap.flash_logits_rows(256, 8, wide_vocab_size=524288) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")  # type: ignore[misc]
@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.gpu_test  # type: ignore[misc]
@pytest.mark.parametrize("rows,k", [(1024, 128), (2048, 256)])  # type: ignore[misc]
def test_flash_wide_correctness(rows: int, k: int) -> None:
    if mcap._flash_topk_kernel(torch.accelerator.current_device_index()) is None:
        pytest.skip("FilteredTopK not available")
    vocab = 17792
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(123)
    x = torch.randn((rows, vocab), dtype=torch.bfloat16, device=device, generator=gen)
    x[0].fill_(1.5)
    x[1, :512] = 10
    x[2].zero_()
    x[2, ::2] = -0.0
    x[3, ::11] = float("nan")
    x[4, ::7] = float("inf")
    x[5].fill_(-float("inf"))
    x[5, -3:] = 2
    original = x.clone()
    temp = torch.ones(rows, dtype=torch.float32, device=device)
    temp[::2] = 0
    scratch = mcap.allocate_mcap_topk_scratch(
        rows, vocab, k, device, select="flash_wide", flash_logits=torch.empty_like(x)
    )
    outputs = (
        torch.empty((rows, k), device=device, dtype=torch.int32),
        torch.empty((rows, k), device=device, dtype=torch.float32),
        torch.empty((rows, k), device=device, dtype=torch.bool),
        torch.empty((rows,), device=device, dtype=torch.int32),
    )
    result = mcap._flash_topk_out(x, temp, k, scratch, *outputs, True)
    assert result is not None
    ids, scores, valid, counts = outputs
    ref = torch.where(torch.isfinite(x), x, -torch.inf).float()
    index = torch.argsort(ref, dim=1, descending=True, stable=True)[:, :k]
    values = ref.gather(1, index)
    mask = torch.isfinite(values)
    assert torch.equal(valid, mask)
    assert torch.equal(counts, mask.sum(1))
    assert torch.equal(ids[mask], index[mask].int())
    expected = values - torch.logsumexp(ref, dim=1, keepdim=True)
    torch.testing.assert_close(scores[mask], expected[mask], rtol=0, atol=4e-6)
    assert torch.isneginf(scores[~mask]).all()
    assert torch.equal(x.view(torch.int16), original.view(torch.int16))
    assert mcap._flash_topk_out(x, temp, k, scratch, *outputs, False) is None

    # The transposed head uses the shared buffer as its GEMM destination.
    shared = scratch.flash_logits
    assert shared is not None
    shared.copy_(original)
    reused = tuple(torch.empty_like(t) for t in outputs)
    mcap.unconstrained_topk_mcap_out(shared, temp, k, scratch, *reused, unit_temperature=True)
    for got, want in zip(reused, outputs, strict=True):
        assert torch.equal(got, want)
    assert not torch.isnan(shared).any()
    assert not torch.signbit(shared[2]).any()
