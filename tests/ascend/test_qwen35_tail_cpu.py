# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare tail queries to full causal attention and verify complete KV writes."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_gr.platforms.npu.qwen35.attention import PrefillTailLayer, full_attention

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_tail_hidden_and_absolute_positions() -> None:
    rng = torch.Generator().manual_seed(135)
    n, tail = 40, 8
    x = torch.randn(n, 8, generator=rng)
    skip = torch.randn(n, 8, generator=rng)
    w = torch.randn(24, 8, generator=rng) / 4
    phase = torch.arange(100).float().unsqueeze(1) / 3
    pos = torch.arange(n) + 13

    def rotate(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a, b = t.chunk(2, -1)
        return torch.cat((a * c[:, None] - b * s[:, None], b * c[:, None] + a * s[:, None]), -1)

    def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q = q.view(-1, 2, 4).transpose(0, 1)
        mask = torch.ones(n, n, dtype=torch.bool).tril()[-q.size(1) :]
        y = F.scaled_dot_product_attention(q, k.unsqueeze(0), v.unsqueeze(0), attn_mask=mask)
        return y.transpose(0, 1).flatten(1)

    rope = SimpleNamespace(
        rotary_dim=2,
        _match_cos_sin_cache_dtype=lambda _: torch.cat([phase.cos(), phase.sin()], 1),
        apply_rotary_emb=SimpleNamespace(forward_native=rotate),
    )
    attn = SimpleNamespace(
        attn_output_gate=True,
        qkv_proj=SimpleNamespace(weight=w, bias=None),
        q_size=8,
        kv_size=4,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        q_norm=F.normalize,
        k_norm=F.normalize,
        rotary_emb=rope,
        attn=sdpa,
        o_proj=lambda t: (t, None),
    )
    layer = SimpleNamespace(
        self_attn=attn,
        layer_type="full_attention",
        layer_scale=False,
        use_attn_reduce_scatter_for_moe=False,
        input_layernorm=lambda t, r: (t + r, t + r),
        post_attention_layernorm=lambda t, r: (t + r, t + r),
        mlp=torch.tanh,
    )

    def reference(t: torch.Tensor) -> torch.Tensor:
        t = F.normalize(t.view(n, -1, 4))
        rot = rotate(t[..., :2], phase[pos].cos(), phase[pos].sin())
        return torch.cat([rot, t[..., 2:]], -1).flatten(1)

    qg, k, v = F.linear(x + skip, w).split([16, 4, 4], -1)
    q, gate = qg.view(n, 2, 8).chunk(2, -1)
    out = sdpa(reference(q), reference(k), v) * gate.flatten(1).sigmoid()
    hidden, residual = PrefillTailLayer(layer, tail)(x, skip, pos)
    expected = (out + (x + skip))[-tail:]
    torch.testing.assert_close(residual, expected)
    torch.testing.assert_close(hidden, expected.tanh())


def test_tail_fia_and_paged_prompt_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    def fia(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: object
    ) -> tuple[torch.Tensor, None]:
        assert kwargs["actual_seq_qlen"] == [128] and kwargs["actual_seq_kvlen"] == [10240]
        assert kwargs["sparse_mode"] == 3 and kwargs["input_layout"] == "TND"
        return q, None

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score_v2=fia)
    )
    q = torch.randn(128, 2, 4)
    k, v = torch.randn(2, 10240, 1, 4)
    slots = torch.arange(10239, -1, -1)
    metadata = SimpleNamespace(
        tail_layer="last",
        seq_lens=(10240,),
        slot_mapping=slots,
        block_table=torch.arange(80),
        causal_mask=torch.zeros(1, dtype=torch.bool),
    )
    cache = torch.zeros(2, 80, 128, 1, 4)
    with pytest.raises(ValueError, match="query suffix"):
        full_attention(SimpleNamespace(layer_name="first"), q, k, v, cache, metadata, 0.5)
    actual = full_attention(SimpleNamespace(layer_name="last"), q, k, v, cache, metadata, 0.5)
    torch.testing.assert_close(actual, q)
    torch.testing.assert_close(cache.flatten(1, 2)[:, slots], torch.stack([k, v]))
