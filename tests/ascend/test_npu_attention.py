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
    from vllm_gr.platforms.npu.attention import (
        AscendAttentionImpl,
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


def test_fp16_paged_prefill_matches_tnd_with_mixed_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    torch_npu = pytest.importorskip("torch_npu")
    import torch
    import torch.nn.functional as F

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from vllm_gr.platforms.npu.attention import (
        AscendAttentionImpl,
        AscendAttentionMetadata,
        create_causal_mask,
    )

    # One request has a 128-token cached prefix and one new token. The
    # second is a cold prompt. Physical pages deliberately run out of order.
    device = torch.device("npu:0")
    rng = torch.Generator().manual_seed(42)
    q = torch.randn((129, 16, 128), generator=rng).half()
    k = torch.randn((257, 8, 128), generator=rng).half()
    v = torch.randn((257, 8, 128), generator=rng).half()
    cache = torch.zeros((2, 4, 128, 8, 128), dtype=q.dtype, device=device)
    cache[0, 3].copy_(k[:128])
    cache[1, 3].copy_(v[:128])
    table = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device=device)
    slots = torch.tensor([128, *range(256, 384)], dtype=torch.int32, device=device)
    mask = create_causal_mask(device)
    meta = AscendAttentionMetadata((0, 1, 129), (129, 128), table, slots, mask)
    impl = AscendAttentionImpl(16, 128, 128**-0.5, 8)
    query = q.to(device)
    actual = impl.forward(
        None, query, k[128:].to(device), v[128:].to(device), cache, meta, torch.empty_like(query)
    )
    tnd, _ = torch_npu.npu_fused_infer_attention_score_v2(
        query,
        cache[0].view(4, 128, -1),
        cache[1].view(4, 128, -1),
        input_layout="TND",
        actual_seq_qlen=[1, 129],
        actual_seq_kvlen=[129, 128],
        block_table=table,
        block_size=128,
        atten_mask=mask,
        sparse_mode=3,
        num_query_heads=16,
        num_key_value_heads=8,
        softmax_scale=128**-0.5,
    )
    torch.testing.assert_close(actual, tnd, atol=0, rtol=0)
    for q_rows, kv_rows, causal in (
        (slice(0, 1), slice(0, 129), False),
        (slice(1, 129), slice(129, 257), True),
    ):
        expected = F.scaled_dot_product_attention(
            q[q_rows].transpose(0, 1).float(),
            k[kv_rows].transpose(0, 1).repeat_interleave(2, 0).float(),
            v[kv_rows].transpose(0, 1).repeat_interleave(2, 0).float(),
            is_causal=causal,
        )
        torch.testing.assert_close(
            actual[q_rows].cpu().float(), expected.transpose(0, 1), atol=0.02, rtol=0.02
        )
