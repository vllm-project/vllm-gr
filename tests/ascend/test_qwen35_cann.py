# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check Qwen3.5 operators against CPU arithmetic and native Ascend Decode."""

from types import SimpleNamespace

import pytest
import torch

from tests.ascend import qwen35_gdn_reference as ref
from tests.helpers.npu import require_npu

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


def test_native_gemma_norm_with_residual() -> None:
    require_npu()
    from vllm.config import CompilationConfig, set_current_vllm_config

    from vllm_gr.platforms.npu.qwen35.model import AscendBeamGemmaNorm

    width, eps = 2048, 1e-6
    config = SimpleNamespace(compilation_config=CompilationConfig(custom_ops=["none"]))
    with set_current_vllm_config(config):
        norm = AscendBeamGemmaNorm(width, eps=eps).to(device="npu", dtype=torch.bfloat16)
    norm.beam_enabled = True

    # The first row sums to repeated [1, 0]. In BF16, 1 + 1/256 rounds to 1.
    x = torch.tensor([[0.75, 0.25], [-1.0, 0.5]], dtype=torch.bfloat16).repeat(1, width // 2)
    residual = torch.tensor([[0.25, -0.25], [0.5, 0.25]], dtype=torch.bfloat16)
    residual = residual.repeat(1, width // 2)
    weight = torch.tensor([1 / 256, -0.25, 0.5, -0.5], dtype=torch.bfloat16).repeat(width // 4)
    with torch.no_grad():
        norm.weight.copy_(weight)
        actual, skip = norm(x.to("npu"), residual.to("npu"))

    # vLLM adds the residual and computes the Gemma offset in FP32 before casting.
    total = x.float() + residual.float()
    normalized = total * torch.rsqrt(total.square().mean(-1, keepdim=True) + eps)
    expected = (normalized * (1.0 + weight.float())).bfloat16()
    torch.testing.assert_close(skip.cpu(), total.bfloat16(), atol=0, rtol=0)
    # The fused path rounds the offset to BF16. Allow one BF16 step, including at ties.
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=torch.finfo(torch.bfloat16).eps)


@pytest.mark.parametrize("prefill", [True, False])  # type: ignore[misc]
def test_native_causal_conv_and_history(prefill: bool) -> None:
    require_npu()
    from vllm_gr.platforms.npu.qwen35.cann_conv import four_tap
    from vllm_gr.platforms.npu.runtime import is_a2_soc

    if is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("CANN 9.3.0 CausalConv1d does not support Atlas A2")

    rng = torch.Generator().manual_seed(135)
    channels = 2048
    weight = (torch.randn(4, channels, generator=rng) * 0.25).bfloat16()
    if prefill:
        x = torch.randn(128, channels, generator=rng).bfloat16()
        past = torch.zeros(1, 3, channels, dtype=torch.bfloat16)
    else:
        x = torch.randn(4, channels, generator=rng).bfloat16()
        bank = torch.randn(2, 3, channels, generator=rng).bfloat16()
        past = bank[[1, 0, 1, 0]]
    expected, history = ref.four_tap(x, weight, past)
    actual, updated = four_tap(
        x.to("npu"), weight.to("npu"), past.to("npu"), prefill=prefill, own_history=True
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=0.008, rtol=0.02)
    torch.testing.assert_close(updated.cpu(), history, atol=0, rtol=0)


@pytest.mark.parametrize("prefill", [True, False])  # type: ignore[misc]
def test_native_gdn_output_and_state(prefill: bool) -> None:
    require_npu()
    import torch_npu

    rng = torch.Generator().manual_seed(351)
    rows, heads, dim = (128 if prefill else 4), 8, 128
    q, k = (
        ref.normalize(torch.randn(rows, heads // 2, dim, generator=rng).bfloat16())
        for _ in range(2)
    )
    v = torch.randn(rows, heads, dim, generator=rng).bfloat16()
    beta = torch.randn(rows, heads, generator=rng).sigmoid().bfloat16()
    g = -torch.rand(rows, heads, generator=rng) * 0.25
    args = (q.to("npu"), k.to("npu"), v.to("npu"))
    scale = dim**-0.5
    if prefill:
        initial = torch.zeros(1, heads, dim, dim, dtype=torch.bfloat16)
        expected, state = ref.chunk(q, k, v, g, beta, initial)
        actual, result = torch_npu.npu_chunk_gated_delta_rule(
            *args,
            beta=beta.to("npu"),
            g=g.to("npu"),
            initial_state=initial.to("npu"),
            actual_seq_lengths=torch.tensor([rows], device="npu", dtype=torch.int32),
            scale=scale,
        )
    else:
        # Gather duplicate beam parents into independent state slots before in-place updates.
        bank = (torch.randn(2, heads, dim, dim, generator=rng) * 0.125).bfloat16()
        initial = bank[[1, 0, 1, 0]]
        expected, state = ref.recurrent(q, k, v, g, beta, initial)
        result = initial.to("npu")
        actual = torch_npu.npu_recurrent_gated_delta_rule(
            *args,
            result,
            beta=beta.to("npu"),
            g=g.to("npu"),
            actual_seq_lengths=torch.ones(rows, device="npu", dtype=torch.int32),
            ssm_state_indices=torch.arange(rows, device="npu", dtype=torch.int32),
            scale=scale,
        )
    # Check both the emitted activations and the state consumed by the next decode.
    assert result.dtype == torch.bfloat16
    torch.testing.assert_close(actual.cpu(), expected, atol=0.0015, rtol=0.03)
    torch.testing.assert_close(result.cpu().float(), state, atol=0.008, rtol=0.03)


def test_incremental_gdn_decode_matches_cann_with_shared_parents() -> None:
    require_npu()
    import torch_npu

    from vllm_gr.platforms.npu.runtime import is_a2_soc

    if is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("Incremental Qwen3.5 GDN requires Ascend 950")

    from vllm_gr.platforms.npu.qwen35.delta_decode import delta_decode

    rng = torch.Generator().manual_seed(42)
    width, heads, dim = 128, 32, 128
    slots = torch.arange(width, device="npu", dtype=torch.int32)
    lengths = torch.ones_like(slots)

    def inputs() -> tuple[torch.Tensor, ...]:
        q, k = (
            ref.normalize(torch.randn(width, heads // 2, dim, generator=rng).bfloat16())
            for _ in range(2)
        )
        v = torch.randn(width, heads, dim, generator=rng).bfloat16()
        g = -torch.nn.functional.softplus(torch.randn(width, heads, generator=rng))
        beta = torch.randn(width, heads, generator=rng).sigmoid().bfloat16()
        return tuple(t.to("npu") for t in (q, k, v, g, beta))

    def native(
        args: tuple[torch.Tensor, ...], bank: torch.Tensor, parents: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, v, g, beta = args
        # CANN updates in place, so siblings need distinct writable slots.
        state = bank.index_select(0, parents)
        y = torch_npu.npu_recurrent_gated_delta_rule(
            q,
            k,
            v,
            state,
            g=g,
            beta=beta,
            actual_seq_lengths=lengths,
            ssm_state_indices=slots,
            scale=dim**-0.5,
        )
        return y, state

    prompt = (torch.randn(1, heads, dim, dim, generator=rng) * 0.125).bfloat16()
    bank = prompt.to("npu")
    parents = torch.zeros(width, dtype=torch.long, device="npu")
    first = inputs()
    expected, full = native(first, bank, parents)
    actual, record = delta_decode(*first, bank, parents, step=0)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)
    assert record.prompt is bank
    torch.testing.assert_close(bank.cpu(), prompt, atol=0, rtol=0)

    saved = tuple(t.cpu() for t in record)
    parents = torch.tensor([127, 0, 127, 57] * 32, dtype=torch.long, device="npu")
    second = inputs()
    expected, _ = native(second, full, parents)
    actual, final = delta_decode(*second, record, parents, step=1)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)
    assert final is record
    for tensor, original in zip(record, saved, strict=True):
        torch.testing.assert_close(tensor.cpu(), original, atol=0, rtol=0)
