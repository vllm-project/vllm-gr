# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check Qwen3.5 operators against CPU arithmetic and native Ascend Decode."""

from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from tests.ascend import qwen35_gdn_reference as ref
from tests.helpers.npu import require_ascend_950, require_npu

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize(("rows", "heads"), [(129, 16), (2049, 1)])  # type: ignore[misc]
def test_dense_gdn_prefill_extreme_gates(rows: int, heads: int) -> None:
    require_npu()
    from vllm_gr.platforms.npu.qwen35.gdn import gdn_prefill
    from vllm_gr.platforms.npu.soc import supports_qwen35_dense

    if not supports_qwen35_dense(torch.npu.get_soc_version()):
        pytest.skip("Qwen3.5 Dense Beam requires Ascend 950")

    dim = 128
    rng = torch.Generator().manual_seed(351)
    q, k, v = (torch.randn(rows, heads, dim, generator=rng).bfloat16() for _ in range(3))
    q, k = ref.normalize(q), ref.normalize(k)
    g = -torch.rand(rows, heads, generator=rng) * 0.25
    beta = torch.rand(rows, heads, generator=rng).bfloat16()
    # Repeated tokens 1000 and 1507 produce these sustained layer-0 log decays.
    g[:64, 0] = -6.8611
    g[64:128, 0] = -10.0904
    beta[63:129, 0] = 1
    # The last row must read the incoming state across a block or window boundary.
    g[-1], beta[-1] = 0, 0
    initial = torch.zeros(1, heads, dim, dim)
    expected, last = ref.chunk(q, k, v, g, beta, initial)
    out, state = gdn_prefill(*(x.to("npu") for x in (q, k, v, g, beta)))
    for actual, reference in ((out, expected), (state, last)):
        assert actual.dtype == torch.bfloat16
        value = actual.cpu().float()
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value, reference, atol=1e-5, rtol=0.004)


@pytest.mark.parametrize("width", [1024, 2048, 3072])  # type: ignore[misc]
def test_native_gemma_norm_with_residual(width: int, monkeypatch: pytest.MonkeyPatch) -> None:
    require_npu()
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    from vllm_gr.platforms.npu.qwen35.model import AscendBeamGemmaNorm
    from vllm_gr.platforms.npu.soc import supports_qwen35_dense

    eps = 1e-6
    config = SimpleNamespace(compilation_config=CompilationConfig(custom_ops=["none"]))
    with set_current_vllm_config(config):
        norm = AscendBeamGemmaNorm(width, eps=eps).to(device="npu", dtype=torch.bfloat16)
    soc = torch.npu.get_soc_version()
    norm.enable_beam(soc)
    native = GemmaRMSNorm.forward_native
    fallbacks = []

    def record_native(self: GemmaRMSNorm, x: torch.Tensor, residual: torch.Tensor) -> object:
        fallbacks.append(True)
        return native(self, x, residual)

    monkeypatch.setattr(GemmaRMSNorm, "forward_native", record_native)

    # The first row sums to repeated [1, 0]. In BF16, 1 + 1/256 rounds to 1.
    x = torch.tensor([[0.75, 0.25], [-1.0, 0.5]], dtype=torch.bfloat16).repeat(1, width // 2)
    residual = torch.tensor([[0.25, -0.25], [0.5, 0.25]], dtype=torch.bfloat16)
    residual = residual.repeat(1, width // 2)
    weight = torch.tensor([1 / 256, -0.25, 0.5, -0.5], dtype=torch.bfloat16).repeat(width // 4)
    with torch.no_grad():
        norm.weight.copy_(weight)
        actual, skip = norm(x.to("npu"), residual.to("npu"))
    fused = supports_qwen35_dense(soc) and width in (1024, 2048)
    assert fallbacks == ([] if fused else [True])

    # vLLM adds the residual and computes the Gemma offset in FP32 before casting.
    total = x.float() + residual.float()
    normalized = total * torch.rsqrt(total.square().mean(-1, keepdim=True) + eps)
    expected = (normalized * (1.0 + weight.float())).bfloat16()
    torch.testing.assert_close(skip.cpu(), total.bfloat16(), atol=0, rtol=0)
    # This tie distinguishes FP32 offset addition from premature BF16 rounding.
    assert expected[0, 0] != normalized[0, 0].bfloat16()
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("width", [1024, 2048])  # type: ignore[misc]
@pytest.mark.parametrize("rows", [1, 3, 32, 40, 64, 128, 256, 10240])  # type: ignore[misc]
def test_gemma_norm_fp32_offset_and_tail(rows: int, width: int) -> None:
    require_npu()
    from vllm_gr.platforms.npu.soc import supports_qwen35_dense

    if not supports_qwen35_dense(torch.npu.get_soc_version()):
        pytest.skip("Qwen3.5 Dense Beam is unsupported on this device")
    from vllm_gr.platforms.npu.ops.gemma_norm import add_gemma_norm

    rng = torch.Generator().manual_seed(42)
    x = torch.randn(rows, width, generator=rng, dtype=torch.bfloat16).to("npu")
    residual = torch.randn(rows, width, generator=rng, dtype=torch.bfloat16).to("npu")
    w = torch.randn(width, generator=rng, dtype=torch.bfloat16).to("npu")
    total = x.float() + residual.float()
    expected = (total * torch.rsqrt(total.square().mean(-1, keepdim=True) + 1e-6)) * (w.float() + 1)
    result = add_gemma_norm(x, residual, w, 1e-6)
    assert result is not None
    actual, skip = result
    torch.testing.assert_close(skip, total.bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)
    assert add_gemma_norm(x[:, ::2], residual[:, ::2], w[::2], 1e-6) is None


@pytest.mark.parametrize(  # type: ignore[misc]
    ("rows", "width", "seed"), [(33, 2048, 42), (65, 2048, 71), (129, 1024, 52), (129, 2048, 96)]
)
def test_gemma_norm_uneven_partitions_use_native_mean(rows: int, width: int, seed: int) -> None:
    require_npu()
    from vllm.config import CompilationConfig, set_current_vllm_config

    from vllm_gr.platforms.npu.ops.gemma_norm import add_gemma_norm
    from vllm_gr.platforms.npu.qwen35.model import AscendBeamGemmaNorm
    from vllm_gr.platforms.npu.soc import supports_qwen35_dense

    soc = torch.npu.get_soc_version()
    if not supports_qwen35_dense(soc):
        pytest.skip("Qwen3.5 Dense Beam is unsupported on this device")
    # The 129-row cases expose BF16 differences when the fixed reduction
    # tree is used for a shape where CANN partitions the rows differently.
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, width, generator=rng).bfloat16().to("npu")
    residual = torch.randn(rows, width, generator=rng).bfloat16().to("npu")
    weight = torch.randn(width, generator=rng).bfloat16().to("npu")
    assert add_gemma_norm(x, residual, weight, 1e-6) is None
    config = SimpleNamespace(compilation_config=CompilationConfig(custom_ops=["none"]))
    with torch.no_grad(), set_current_vllm_config(config):
        norm = AscendBeamGemmaNorm(width, eps=1e-6).to(device="npu", dtype=torch.bfloat16)
        norm.enable_beam(soc)
        norm.weight.copy_(weight)
        actual, actual_skip = norm(x, residual)
    total = x.float() + residual.float()
    normalized = total * torch.rsqrt(total.square().mean(-1, keepdim=True) + 1e-6)
    expected = normalized * (1.0 + weight.float())
    torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(actual_skip, total.bfloat16(), atol=0, rtol=0)


@pytest.mark.parametrize("prefill", [True, False])  # type: ignore[misc]
def test_native_causal_conv_and_history(prefill: bool) -> None:
    require_npu()
    from vllm_gr.platforms.npu.qwen35.cann_conv import four_tap
    from vllm_gr.platforms.npu.soc import supports_qwen35_dense

    if not supports_qwen35_dense(torch.npu.get_soc_version()):
        pytest.skip("Qwen3.5 Dense Beam requires Ascend 950")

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
    device_past = past.to("npu")
    actual, updated = four_tap(
        x.to("npu"), weight.to("npu"), device_past, prefill=prefill, own_history=True
    )
    assert updated.data_ptr() == device_past.data_ptr()
    torch.testing.assert_close(actual.cpu(), expected, atol=0.008, rtol=0.02)
    torch.testing.assert_close(updated.cpu(), history, atol=0, rtol=0)


@pytest.mark.parametrize(  # type: ignore[misc]
    "rows,z_heads", [(128, 64), (129, 16), (10240, 16), (128, 32)]
)
def test_gated_norm_rounds_only_after_gating(rows: int, z_heads: int) -> None:
    require_ascend_950()
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNormGated

    from vllm_gr.platforms.npu.ops.gated_norm import gated_norm

    config = SimpleNamespace(compilation_config=CompilationConfig(custom_ops=["none"]))
    with set_current_vllm_config(config), torch.no_grad():
        norm = RMSNormGated(128, eps=1e-6, norm_before_gate=True).to("npu", torch.bfloat16)
        rng = torch.Generator().manual_seed(42)
        x = torch.randn(rows, 16, 128, generator=rng).bfloat16().to("npu")
        z = torch.randn(rows, z_heads, 128, generator=rng).bfloat16().to("npu")
        z = z[:, -16:]
        norm.weight.copy_(torch.randn(128, generator=rng))
        x[0, 0] = 1
        z[0, 0] = 0.5
        norm.weight[0] = 0.75
        expected = norm.forward_native(x, z)
        with patch.object(norm, "forward_native", wraps=norm.forward_native) as native:
            result = gated_norm(norm, x, z)
        # Only the unsupported 32-head row stride should fall back to vLLM.
        assert native.call_count == int(z_heads == 32)
        assert result[0, 0, 0].item() == 0.2333984375
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


def test_dense_gdn_prefill_layer() -> None:
    require_npu()
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNormGated

    from vllm_gr.platforms.npu.qwen35 import model
    from vllm_gr.platforms.npu.soc import supports_qwen35_dense

    if not supports_qwen35_dense(torch.npu.get_soc_version()):
        pytest.skip("Qwen3.5 Dense Beam requires Ascend 950")

    rng = torch.Generator().manual_seed(817)
    heads, dim, hidden = 16, 128, 1024
    width = heads * dim
    eps = 1e-6

    def sample(*shape: int) -> torch.Tensor:
        # Small dyadic inputs keep projection sums exact before the BF16 store.
        return torch.randint(-2, 3, shape, generator=rng).bfloat16()

    def projection(weight: torch.Tensor) -> Callable[[torch.Tensor], tuple[torch.Tensor, None]]:
        w = weight.to("npu")
        return lambda x: (F.linear(x, w), None)

    qkvz, gate_weights, out = (
        sample(*shape) / 64 for shape in [(4 * width, hidden), (2 * heads, hidden), (hidden, width)]
    )
    kernel = sample(4, 3 * width) / 8
    a_log, dt, gamma = sample(heads).float() / 4, sample(heads) / 4, 1 + sample(dim) / 8
    config = SimpleNamespace(compilation_config=CompilationConfig(custom_ops=["none"]))
    with set_current_vllm_config(config):
        norm = RMSNormGated(dim, eps=eps, norm_before_gate=True).to("npu", torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(gamma)
    layer = SimpleNamespace(
        beam_enabled=True,
        parents=None,
        delta_step=None,
        direct_prefill=False,
        key_dim=width,
        value_dim=width,
        num_v_heads=heads,
        head_k_dim=dim,
        head_v_dim=dim,
        in_proj_qkvz=projection(qkvz),
        in_proj_ba=projection(gate_weights),
        conv1d=SimpleNamespace(weight=kernel.t().contiguous().to("npu")),
        A_log=a_log.to("npu"),
        dt_bias=dt.to("npu"),
        norm=norm,
        out_proj=projection(out),
    )
    for n in (1, 63, 64, 65, 127, 128, 129):
        x = sample(n, hidden)
        with torch.no_grad(), patch.object(model, "four_tap", wraps=model.four_tap) as conv:
            actual = model.AscendGDN.forward(layer, x.to("npu"))
        history, state = layer.state
        assert history.data_ptr() == conv.call_args.args[2].data_ptr()

        # Independent CPU projections, convolution, recurrence and gated normalization.
        q, k, v, z = (F.linear(x.float(), w.float()).bfloat16() for w in qkvz.chunk(4))
        b, a = (F.linear(x.float(), w.float()).bfloat16() for w in gate_weights.chunk(2))
        mixed = torch.cat((q, k, v), dim=-1)
        y, past = ref.four_tap(mixed, kernel, x.new_zeros(1, 3, 3 * width))
        q, k, v = y.view(n, 3, heads, dim).unbind(1)
        g = -a_log.exp() * F.softplus(a.float() + dt.float())
        o, last = ref.chunk(
            ref.normalize(q),
            ref.normalize(k),
            v,
            g,
            b.float().sigmoid().bfloat16(),
            torch.zeros(1, heads, dim, dim),
        )
        f = F.rms_norm(o.bfloat16().float(), (dim,), gamma.float(), eps) * F.silu(
            z.view_as(o).float()
        )
        expected = F.linear(f.bfloat16().view(n, width).float(), out.float()).bfloat16()
        torch.testing.assert_close(history.cpu(), past, atol=0, rtol=0)
        torch.testing.assert_close(state.cpu().float(), last, atol=0.008, rtol=0.03)
        torch.testing.assert_close(actual.cpu(), expected, atol=0.035, rtol=0.03)


def test_gdn_decode_raw_gates() -> None:
    require_npu()
    from vllm_gr.platforms.npu.qwen35.gdn import gdn_decode

    rng = torch.Generator().manual_seed(351)
    rows, heads, dim = 4, 16, 128
    q, k = (
        ref.normalize(torch.randn(rows, heads, dim, generator=rng).bfloat16()) for _ in range(2)
    )
    v = torch.randn(rows, heads, dim, generator=rng).bfloat16()
    beta = torch.randn(rows, heads, generator=rng).sigmoid().bfloat16()
    g = -torch.rand(rows, heads, generator=rng) * 0.25
    beta[0, 3], beta[1], g[2] = 1, 0, -10
    bank = (torch.randn(2, heads, dim, dim, generator=rng) * 0.125).bfloat16()
    parents = torch.tensor([1, 0, 1, 0])
    expected, state = ref.recurrent(q, k, v.float(), g, beta, bank[parents])
    source = bank.to("npu")
    actual, result = gdn_decode(
        *(x.to("npu") for x in (q, k, v, g, beta)), source, parents.to("npu")
    )
    assert torch.equal(source.cpu(), bank)
    for got, target in ((actual, expected), (result, state)):
        assert got.dtype == torch.bfloat16
        torch.testing.assert_close(got.cpu().float(), target, atol=1e-5, rtol=0.004)


def test_incremental_gdn_dispatch() -> None:
    require_ascend_950()
    from vllm_gr.platforms.npu.ops.gdn_kernel import delta_decode
    from vllm_gr.platforms.npu.qwen35.model import _select_delta_decode

    config = SimpleNamespace(
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
    )
    soc = torch.npu.get_soc_version()
    assert _select_delta_decode(config, torch.bfloat16, soc) is delta_decode
    config.linear_key_head_dim = config.linear_value_head_dim = 256
    assert _select_delta_decode(config, torch.bfloat16, soc) is None
