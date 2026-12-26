# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise Qwen3.5 GDN layout and cache ownership without an NPU."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("rows", "decode", "quantized", "direct"),
    [
        (10240, False, False, True),
        (128, True, False, False),
        (63, False, False, True),
        (10240, False, True, False),
    ],
)
def test_gdn_layout(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    decode: bool,
    quantized: bool,
    direct: bool,
) -> None:
    from vllm_gr.platforms.npu.qwen35.model import AscendGDN

    # Keep the 10K graph geometry while reducing the head and hidden sizes.
    rng = torch.Generator().manual_seed(57)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=rng).bfloat16()

    class Projection:
        bias: torch.Tensor | None = None

        def __init__(self, width: int, out: int) -> None:
            self.weight = sample(out, width)
            self.calls = 0

        def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            self.calls += 1
            return F.linear(x, self.weight), None

    model = SimpleNamespace(
        beam_enabled=True,
        delta_step=None,
        key_dim=16,
        value_dim=32,
        num_v_heads=4,
        head_k_dim=8,
        head_v_dim=8,
        layer_idx=1,
        quant_config=object() if quantized else None,
        in_proj_qkvz=Projection(16, 96),
        in_proj_ba=Projection(16, 8),
        conv1d=Projection(4, 64),
        A_log=sample(4).float(),
        dt_bias=sample(4),
        out_proj=Projection(32, 16),
        norm=SimpleNamespace(weight=sample(8)),
        layer_norm_epsilon=1e-5,
    )

    def causal(x: torch.Tensor, state: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        assert x.is_contiguous()
        data = torch.cat([state, x.view(len(state), -1, x.shape[-1])], dim=1)
        state.copy_(data[:, -3:])
        y = sum(data[:, i : i + data.shape[1] - 3] * w[i] for i in range(4))
        return F.silu(y).reshape_as(x)

    def rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, None]:
        assert x.is_contiguous()
        norms.append(x.shape)
        return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).to(x.dtype), None

    def observe(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, g: torch.Tensor
    ) -> torch.Tensor:
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        observed.extend((q, k, v, beta, g))
        return v + q.repeat_interleave(2, 1) * k.repeat_interleave(2, 1)

    def chunk(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        initial_state: torch.Tensor,
        beta: torch.Tensor,
        g: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert not decode
        return observe(q, k, v, beta, g), initial_state + 1

    def recurrent(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        state: torch.Tensor,
        *,
        beta: torch.Tensor,
        g: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        assert decode and torch.equal(ssm_state_indices, torch.arange(rows))
        state.add_(1)
        return observe(q, k, v, beta, g)

    conv = SimpleNamespace(
        causal_conv1d_fn=lambda x, w, bias, s, starts, **kw: causal(x, s, w),
        causal_conv1d_update=lambda x, s, w, **kw: causal(x, s, w),
    )
    npu = SimpleNamespace(
        npu_rms_norm=rms,
        npu_chunk_gated_delta_rule=chunk,
        npu_recurrent_gated_delta_rule=recurrent,
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", conv)
    monkeypatch.setitem(sys.modules, "torch_npu", npu)

    x = sample(rows, 16)
    bank = (sample(5, 3, 64), sample(5, 4, 8, 8))
    original = tuple(t.clone() for t in bank)
    results: list[tuple[torch.Tensor, ...]] = []
    observed: list[torch.Tensor]
    norms: list[torch.Size]
    for enabled in (False, True):
        observed, norms = [], []
        model.parents = torch.arange(rows) % len(bank[0]) if decode else None
        model.state = bank if decode else None
        model.in_proj_qkvz.calls = 0
        model.direct_prefill = enabled
        output = AscendGDN.forward(model, x)
        # Fail if the optimized projection or split Q/K normalization is skipped.
        assert model.in_proj_qkvz.calls == (0 if enabled and direct else 1)
        assert len(norms) == (3 if enabled and direct else 2)
        assert len(observed) == 5
        assert model.state is not None
        history, recurrent_state = model.state
        results.append((*observed, output, history, recurrent_state))
        # Repeated parent indices must never alias a live history or state.
        for state, before in zip(bank, original, strict=True):
            torch.testing.assert_close(state, before, rtol=0, atol=0)
    for old, new in zip(*results, strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)


def test_gemma_norm_is_opt_in_per_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    from vllm_gr.platforms.npu.qwen35.model import AscendBeamGemmaNorm

    config = SimpleNamespace(compilation_config=CompilationConfig(custom_ops=["none"]))
    with set_current_vllm_config(config):
        first = GemmaRMSNorm(8)
        second = GemmaRMSNorm(8)
    assert isinstance(first, AscendBeamGemmaNorm)
    weight = first.weight
    first.beam_enabled = True
    x = torch.ones(2, 8)
    torch.testing.assert_close(second(x), F.rms_norm(x, (8,), eps=1e-6))
    npu = SimpleNamespace(npu_gemma_rms_norm=lambda x, w, eps: (x * w, None))
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    with torch.no_grad():
        weight.fill_(2)
        assert torch.equal(first(x), 2 * x)
        first.load_state_dict({"weight": torch.full_like(weight, 3)})
        assert first.weight is weight
        assert torch.equal(first(x), 3 * x)
