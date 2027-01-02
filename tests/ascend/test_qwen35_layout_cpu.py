# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check Qwen3.5 GDN dispatch and decoder isolation without an NPU."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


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

    layer = SimpleNamespace(graph_enabled=False)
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
