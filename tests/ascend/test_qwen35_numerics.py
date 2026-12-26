# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU numerical oracles for the eager Ascend hybrid decoder."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.ascend.qwen35_gdn_reference import chunk, four_tap, normalize, recurrent
from vllm_gr.platforms.npu.attention import AscendAttentionImpl, BeamDecodeMetadata

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("length", [1, 63, 64, 65, 129])  # type: ignore[misc]
def test_chunk_matches_recurrence(length: int) -> None:
    rng = torch.Generator().manual_seed(29)
    q, k = (normalize(torch.randn(length, 2, 8, generator=rng)) for _ in range(2))
    v = torch.randn(length, 4, 8, generator=rng)
    g = -torch.rand(length, 4, generator=rng)
    beta = torch.rand(length, 4, generator=rng)
    initial = torch.randn(1, 4, 8, 8, generator=rng)
    actual, last = chunk(q, k, v, g, beta, initial)
    state = initial.clone()
    expected: list[torch.Tensor] = []
    for i in range(length):
        pos = slice(i, i + 1)
        row, state = recurrent(q[pos], k[pos], v[pos], g[pos], beta[pos], state)
        expected.append(row)
    torch.testing.assert_close(actual, torch.cat(expected), rtol=1e-4, atol=2e-5)
    torch.testing.assert_close(last, state, rtol=1e-4, atol=2e-5)


def test_causal_conv_repeated_parents() -> None:
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(3, 7, generator=rng)
    w = torch.randn(4, 7, generator=rng)
    past = torch.randn(2, 3, 7, generator=rng)
    parents = torch.tensor([1, 0, 1])
    y, state = four_tap(x, w, past[parents])
    expected = torch.cat((past[parents], x[:, None]), dim=1)
    torch.testing.assert_close(y, F.silu((expected * w).sum(dim=1)))
    torch.testing.assert_close(state, expected[:, -3:])


@pytest.mark.parametrize("step", [0, 1, 3])  # type: ignore[misc]
def test_beam_decode_noncontiguous_pages(step: int, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    def fia(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        input_layout: str,
        num_query_heads: int,
        num_key_value_heads: int,
        softmax_scale: float,
        atten_mask: torch.Tensor,
        sparse_mode: int,
    ) -> tuple[torch.Tensor, None]:
        assert input_layout == "BSND" and sparse_mode == 1
        repeat = num_query_heads // num_key_value_heads
        result = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.repeat_interleave(repeat, dim=2).transpose(1, 2),
            v.repeat_interleave(repeat, dim=2).transpose(1, 2),
            attn_mask=~atten_mask,
            scale=softmax_scale,
        )
        return result.transpose(1, 2), None

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score_v2=fia)
    )
    rng = torch.Generator().manual_seed(37)
    q = torch.randn(3, 4, 256, generator=rng)
    k, v = (torch.randn(3, 2, 256, generator=rng) for _ in range(2))
    cache = torch.randn(2, 4, 128, 2, 256, generator=rng)
    original = cache.clone()
    suffix = torch.randn(2, 1, 3, 2, 5, 256, generator=rng)
    metadata = BeamDecodeMetadata(
        prefix_lens=torch.tensor([137]),
        block_table=torch.tensor([[3, 1, 2]]),
        suffix_caches={"attn": (suffix[0], suffix[1])},
        decode_step=step,
    )
    expected: list[torch.Tensor] = []
    for beam in range(3):
        keys, values = [
            torch.cat(
                (
                    pages[[3, 1]].flatten(0, 1)[:137],
                    history[0, beam, :, :step].transpose(0, 1),
                    current[beam, None],
                )
            )
            .repeat_interleave(2, dim=1)
            .transpose(0, 1)
            for pages, history, current in zip(cache, suffix, (k, v), strict=True)
        ]
        expected.append(F.scaled_dot_product_attention(q[beam, :, None], keys, values)[:, 0])
    impl = AscendAttentionImpl(4, 256, 256**-0.5, 2)
    out = impl.forward(
        SimpleNamespace(layer_name="attn"), q, k, v, cache, metadata, torch.empty_like(q)
    )
    torch.testing.assert_close(out, torch.stack(expected))
    torch.testing.assert_close(cache, original)
    for bank, token in zip(suffix, (k, v), strict=True):
        torch.testing.assert_close(bank[0, :, :, step], token)


@pytest.mark.parametrize("prefill", [True, False])  # type: ignore[misc]
def test_native_depthwise_history(prefill: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from vllm_gr.platforms.npu.qwen35.cann_conv import four_tap as native_conv

    def causal(x: torch.Tensor, state: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        prompts = torch.cat((state, x.reshape(len(state), -1, x.shape[-1])), dim=1)
        y = F.conv1d(prompts.transpose(1, 2).float(), weight.T[:, None].float(), groups=x.shape[-1])
        state.copy_(prompts[:, -3:])
        return F.silu(y.transpose(1, 2)).reshape_as(x).to(x.dtype)

    def fn(
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None,
        state: torch.Tensor,
        starts: torch.Tensor,
        *,
        activation: str,
        null_block_id: int,
    ) -> torch.Tensor:
        assert x.ndim == 2 and starts.tolist() == [0, len(x)] and bias is None
        assert activation == "silu" and null_block_id == -1
        return causal(x, state, w)

    def update(
        x: torch.Tensor,
        state: torch.Tensor,
        w: torch.Tensor,
        *,
        activation: str,
        max_query_len: int,
        null_block_id: int,
    ) -> torch.Tensor:
        assert x.shape[1] == max_query_len == 1 and x.ndim == 3
        assert activation == "silu" and null_block_id == -1
        return causal(x, state, w)

    stub = SimpleNamespace(causal_conv1d_fn=fn, causal_conv1d_update=update)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", stub)

    rng = torch.Generator().manual_seed(91)
    parents = torch.tensor([0]) if prefill else torch.tensor([1, 0, 1])
    past = torch.randn(2, 3, 8, generator=rng).bfloat16()[parents]
    x = torch.randn(17 if prefill else len(parents), 8, generator=rng).bfloat16()
    weight = torch.randn(4, 8, generator=rng).bfloat16()
    if prefill:
        past.zero_()
    data = torch.cat([past, x.view(len(parents), -1, 8)], dim=1)
    ref = sum(data[:, i : i + data.size(1) - 3].float() * weight[i].float() for i in range(4))
    actual, state = native_conv(x, weight, past, prefill=prefill)
    assert actual.dtype == state.dtype == torch.bfloat16
    torch.testing.assert_close(state, data[:, -3:], rtol=0, atol=0)
    torch.testing.assert_close(actual, F.silu(ref).reshape_as(x).bfloat16(), atol=0.008, rtol=0.016)

    # The prior cache may be reused by a sibling beam.
    torch.testing.assert_close(past, data[:, :3], rtol=0, atol=0)
    assert state.data_ptr() != past.data_ptr()
