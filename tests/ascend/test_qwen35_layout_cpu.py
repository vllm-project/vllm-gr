# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise Qwen3.5 GDN layout and cache ownership without an NPU."""

from __future__ import annotations

import sys
import weakref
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

    gamma = sample(8).float()

    def gated(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return (F.rms_norm(x.float(), (8,), gamma, 1e-5) * F.silu(z.float())).to(x.dtype)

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
        norm=SimpleNamespace(forward_native=gated),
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

    def gdn(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        prior: torch.Tensor | None = None,
        parents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        observed.extend((q, k, v, beta, g))
        out = v + q.repeat_interleave(2, 1) * k.repeat_interleave(2, 1)
        if prior is None:
            assert not decode
            return out, v.new_ones((1, 4, 8, 8))
        assert decode and parents is not None
        return out, prior.index_select(0, parents) + 1

    conv = SimpleNamespace(
        causal_conv1d_fn=lambda x, w, bias, s, starts, **kw: causal(x, s, w),
        causal_conv1d_update=lambda x, s, w, **kw: causal(x, s, w),
    )
    npu = SimpleNamespace(npu_rms_norm=rms)
    monkeypatch.setattr("vllm_gr.platforms.npu.qwen35.model.gdn_prefill", gdn)
    monkeypatch.setattr("vllm_gr.platforms.npu.qwen35.model.gdn_decode", gdn)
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
        assert len(norms) == (2 if enabled and direct else 1)
        assert len(observed) == 5
        assert model.state is not None
        history, recurrent_state = model.state
        results.append((*observed, output, history, recurrent_state))
        # Repeated parent indices must never alias a live history or state.
        for state, before in zip(bank, original, strict=True):
            torch.testing.assert_close(state, before, rtol=0, atol=0)
    for old, new in zip(*results, strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)


def test_prefill_z_replaces_profile_storage_before_capture() -> None:
    from vllm_gr.platforms.npu.qwen35.model import _PrefillZ

    projection = _PrefillZ(object())
    x = torch.empty(18, 2)
    profile = weakref.ref(projection.output(x, 8))
    captured = projection.output(x[:16], 8)
    assert profile() is None
    assert projection.output(x[:16], 8) is captured


def test_delta_dispatch_uses_request_length(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.qwen35.model import (
        AscendQwen35ForCausalLM,
        _select_delta_decode,
    )

    kernel = object()
    monkeypatch.setitem(
        sys.modules,
        "vllm_gr.platforms.npu.ops.gdn_kernel",
        SimpleNamespace(delta_decode=kernel),
    )
    config = SimpleNamespace(
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
    )
    assert _select_delta_decode(config, torch.bfloat16, 260) is kernel
    for soc in (220, 999):
        assert _select_delta_decode(config, torch.bfloat16, soc) is None
    assert _select_delta_decode(config, torch.float16, 260) is None
    for override in (
        dict(linear_num_key_heads=8),
        dict(linear_num_value_heads=8),
        dict(linear_num_key_heads=0, linear_num_value_heads=0),
        dict(linear_value_head_dim=64),
        dict(linear_key_head_dim=256, linear_value_head_dim=256),
    ):
        invalid = SimpleNamespace(**(vars(config) | override))
        assert _select_delta_decode(invalid, torch.bfloat16, 260) is None

    layer = SimpleNamespace(direct_prefill=False)
    model = SimpleNamespace(gdn_layers=(layer,), delta_decode=kernel)
    # An eager worker can alternate short and long sessions. The third
    # Decode must never see a terminal second-step delta record.
    for steps in (2, 3, 1, 5):
        for i in range(steps):
            parents = torch.zeros(64 if i == 0 else 128, dtype=torch.int32)
            AscendQwen35ForCausalLM.reorder_gdn_state(model, parents, step=i, decode_steps=steps)
            assert layer.delta_step == (i if steps <= 2 else None)
            assert layer.parents.dtype == torch.long
        AscendQwen35ForCausalLM.clear_gdn_state(model)
        assert layer.state is layer.parents is layer.delta_step is None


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
