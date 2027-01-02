# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU numerical oracles for the eager Ascend hybrid decoder."""

import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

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
    expected: list[Tensor] = []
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


@pytest.mark.parametrize(  # type: ignore[misc]
    ("length", "step", "blocks"),
    [
        (127, 0, [3]),
        (128, 1, [3]),
        (129, 1, [3, 1, 2]),
        (137, 3, [3, 1, 2]),
        pytest.param(129, 1, [3], id="truncated-table"),
    ],
)
def test_beam_decode_noncontiguous_pages(
    length: int, step: int, blocks: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fia(q: Tensor, k: Tensor, v: Tensor, **options: Any) -> tuple[Tensor, None]:
        assert options["input_layout"] == "BSND" and options["sparse_mode"] == 1
        assert options["num_query_heads"] == 4 and options["num_key_value_heads"] == 2
        result = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.repeat_interleave(2, dim=2).transpose(1, 2),
            v.repeat_interleave(2, dim=2).transpose(1, 2),
            attn_mask=~options["atten_mask"],
            scale=options["softmax_scale"],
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
        # A meta tensor cannot be read back with item(). The host length suffices.
        prefix_lens=torch.empty(1, dtype=torch.int32, device="meta"),
        fixed_prefix=length,
        block_table=torch.tensor([blocks]),
        suffix_caches={"attn": (suffix[0], suffix[1])},
        decode_step=step,
    )
    impl = AscendAttentionImpl(4, 256, 256**-0.5, 2)
    layer = SimpleNamespace(layer_name="attn")
    if length > len(blocks) * 128:
        before = suffix.clone()
        with pytest.raises(ValueError, match="Truncated Qwen3.5 prefix table"):
            impl.forward(layer, q, k, v, cache, metadata, torch.empty_like(q))
        assert torch.equal(suffix, before) and torch.equal(cache, original)
        return

    # Compute each beam independently so another beam's suffix cannot affect its result.
    prompt = cache[:, [3, 1]].flatten(1, 2)[:, :length]
    past = suffix[:, 0, :, :, :step].transpose(2, 3)
    current = torch.stack((k, v))
    expected = []
    for beam in range(3):
        kv = torch.cat((prompt, past[:, beam], current[:, beam, None]), dim=1)
        keys, values = kv.repeat_interleave(2, dim=2).transpose(1, 2)
        expected.append(F.scaled_dot_product_attention(q[beam, :, None], keys, values)[:, 0])
    out = impl.forward(layer, q, k, v, cache, metadata, torch.empty_like(q))
    torch.testing.assert_close(out, torch.stack(expected))
    torch.testing.assert_close(cache, original)
    for bank, token in zip(suffix, (k, v), strict=True):
        torch.testing.assert_close(bank[0, :, :, step], token)


@pytest.mark.parametrize("prefill", [True, False])  # type: ignore[misc]
def test_native_depthwise_history(prefill: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.qwen35.cann_conv import four_tap as native_conv

    def causal(x: Tensor, state: Tensor, weight: Tensor) -> Tensor:
        prompts = torch.cat((state, x.reshape(len(state), -1, x.shape[-1])), dim=1)
        y = F.conv1d(prompts.transpose(1, 2).float(), weight.T[:, None].float(), groups=x.shape[-1])
        state.copy_(prompts[:, -3:])
        return F.silu(y.transpose(1, 2)).reshape_as(x).to(x.dtype)

    def fn(
        x: Tensor, w: Tensor, bias: Tensor | None, state: Tensor, starts: Tensor, **options: object
    ) -> Tensor:
        assert prefill and x.ndim == 2 and starts.tolist() == [0, len(x)] and bias is None
        assert options == {"activation": "silu", "null_block_id": -1}
        return causal(x, state, w)

    def update(x: Tensor, state: Tensor, w: Tensor, **options: object) -> Tensor:
        assert not prefill and x.ndim == 3 and x.shape[1] == 1
        assert options == {"activation": "silu", "null_block_id": -1, "max_query_len": 1}
        return causal(x, state, w)

    stub = SimpleNamespace(causal_conv1d_fn=fn, causal_conv1d_update=update)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", stub)

    rng = torch.Generator().manual_seed(91)
    parents = torch.tensor([0]) if prefill else torch.tensor([1, 0, 1])
    parent_bank = torch.randn(2, 3, 8, generator=rng).bfloat16()
    past = parent_bank.index_select(0, parents)
    x = torch.randn(17 if prefill else len(parents), 8, generator=rng).bfloat16()
    weight = torch.randn(4, 8, generator=rng).bfloat16()
    if prefill:
        past.zero_()
    before = past.clone()
    expected, history = four_tap(x, weight, past)
    actual, state = native_conv(x, weight, past, prefill=prefill)
    assert actual.dtype == state.dtype == torch.bfloat16
    torch.testing.assert_close(state, history, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.016)

    # The prior cache may be reused by a sibling beam.
    torch.testing.assert_close(past, before, rtol=0, atol=0)
    assert state.data_ptr() != past.data_ptr()

    y, updated = native_conv(x, weight, past, prefill=prefill, own_history=True)
    assert updated.data_ptr() == past.data_ptr()
    assert torch.equal(updated, state) and torch.equal(y, actual)
    if not prefill:
        # index_select gives each child private storage, even for repeated parents.
        assert torch.equal(parent_bank.index_select(0, parents), before)
