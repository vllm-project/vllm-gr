# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Real Ascend paged attention versus an independent FP32 CPU oracle."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])  # type: ignore[misc]
def test_paged_attention_matches_causal_oracle(
    dtype_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    pytest.importorskip("torch_npu")
    import torch
    import torch.nn.functional as F

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from vllm_gr.platforms.npu.backend.attention.backend import AscendAttentionImpl
    from vllm_gr.platforms.npu.backend.attention.metadata import (
        AscendAttentionMetadata,
        create_causal_mask,
    )

    dtype = getattr(torch, dtype_name)
    device = torch.device("npu:0")
    rng = torch.Generator().manual_seed(123)
    q = torch.randn((258, 16, 128), generator=rng).to(dtype)
    k = torch.randn((258, 8, 128), generator=rng).to(dtype)
    v = torch.randn((258, 8, 128), generator=rng).to(dtype)
    # Right-down causal positions over three non-contiguous physical pages.
    pages = (3, 1, 4)
    slots = torch.tensor(
        [pages[i // 128] * 128 + i % 128 for i in range(len(q))], dtype=torch.int32, device=device
    )
    table = torch.tensor([pages], dtype=torch.int32, device=device)
    impl = AscendAttentionImpl(16, 128, 128**-0.5, 8)
    cache = torch.zeros((2, 5, 128, 8, 128), dtype=dtype, device=device)
    mask = create_causal_mask(device)

    def run(start: int, end: int) -> torch.Tensor:
        x = q[start:end].to(device)
        metadata = AscendAttentionMetadata((0, end - start), (end,), table, slots[start:end], mask)
        out = impl.forward(
            None,
            x,
            k[start:end].to(device),
            v[start:end].to(device),
            cache,
            metadata,
            torch.empty_like(x),
        )
        allowed = torch.arange(end)[None, :] <= torch.arange(start, end)[:, None]
        expected = (
            F.scaled_dot_product_attention(
                q[start:end].transpose(0, 1).unsqueeze(0).float(),
                k[:end].transpose(0, 1).repeat_interleave(2, 0).unsqueeze(0).float(),
                v[:end].transpose(0, 1).repeat_interleave(2, 0).unsqueeze(0).float(),
                attn_mask=allowed,
                scale=128**-0.5,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
        torch.testing.assert_close(out.cpu().float(), expected, atol=0.02, rtol=0.02)
        return out.cpu()

    cold = run(0, 257)
    prefix = cache[:, pages[:2]].clone()
    # Replicate a full-block cache hit and a partial hit with the same Q/K/V.
    torch.testing.assert_close(run(256, 257).float(), cold[-1:].float(), atol=0.02, rtol=0.02)
    torch.testing.assert_close(run(128, 257).float(), cold[128:].float(), atol=0.02, rtol=0.02)
    torch.testing.assert_close(cache[:, pages[:2]], prefix, atol=0, rtol=0)
    run(257, 258)
    for i, page in enumerate(pages):
        start, end = i * 128, min((i + 1) * 128, len(q))
        torch.testing.assert_close(
            cache[0, page, : end - start].cpu(), k[start:end], atol=0, rtol=0
        )
        torch.testing.assert_close(
            cache[1, page, : end - start].cpu(), v[start:end], atol=0, rtol=0
        )
