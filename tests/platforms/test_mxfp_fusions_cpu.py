# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-side checks for native MXFP producer and consumer contracts."""

import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.platforms.ascend.quantization.fusions import MXRMSNorm, MXSwiGLU
from vllm_gr.platforms.ascend.quantization.models import qwen3
from vllm_gr.platforms.ascend.quantization.mxfp import MXFormat

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_norm_preserves_parameter_and_returns_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    weight = torch.nn.Parameter(torch.ones(32, dtype=torch.bfloat16), requires_grad=False)
    norm = MXRMSNorm(SimpleNamespace(weight=weight, variance_epsilon=1e-6), fmt=MXFormat.MXFP8)
    x = torch.ones(2, 32, dtype=torch.bfloat16)
    q = x.to(torch.float8_e4m3fn)
    scale = torch.ones(2, 1, dtype=torch.uint8)
    op = Mock(return_value=(q, scale, None))
    monkeypatch.setattr(torch.ops.npu, "npu_rms_norm_dynamic_mx_quant", op, raising=False)
    assert dict(norm.named_parameters())["weight"] is weight
    assert norm(x) == (q, scale)
    op.assert_called_once_with(
        x, weight, epsilon=1e-6, dst_type=torch.float8_e4m3fn, round_mode="rint"
    )


def test_add_norm_keeps_residual_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    weight = torch.nn.Parameter(torch.ones(32, dtype=torch.bfloat16), requires_grad=False)
    norm = MXRMSNorm(SimpleNamespace(weight=weight, variance_epsilon=1e-6), fmt=MXFormat.MXFP8)
    x = torch.ones(2, 32, dtype=torch.bfloat16)
    residual = x.clone()
    q = x.to(torch.float8_e4m3fn)
    updated = x + residual
    scale = torch.ones(2, 1, dtype=torch.uint8)
    op = Mock(return_value=(q, updated, scale, None))
    monkeypatch.setattr(torch.ops.npu, "npu_add_rms_norm_dynamic_mx_quant", op, raising=False)
    assert norm(x, residual) == ((q, scale), updated)
    op.assert_called_once_with(
        x, residual, weight, epsilon=1e-6, dst_type=torch.float8_e4m3fn, round_mode="rint"
    )


def test_swiglu_reinterprets_fp8_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    x = torch.ones(2, 64, dtype=torch.bfloat16)
    raw = torch.arange(64, dtype=torch.uint8).reshape(2, 32)
    scale = torch.ones(2, 1, dtype=torch.uint8)
    op = Mock(return_value=(raw, scale))
    monkeypatch.setattr(torch.ops.npu, "npu_swiglu_mx_quant", op, raising=False)
    q, actual_scale = MXSwiGLU(fmt=MXFormat.MXFP8)(x)
    assert q.dtype == torch.float8_e4m3fn
    assert q.data_ptr() == raw.data_ptr()
    assert torch.equal(q.view(torch.uint8), raw)
    assert actual_scale is scale
    op.assert_called_once_with(
        x,
        activate_left=True,
        swiglu_mode=0,
        dst_type=torch.float8_e4m3fn,
        round_mode="rint",
        scale_alg=0,
    )


def test_mxfp4_preserves_packed_bytes_and_output_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    fp4 = object()
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(float4_e2m1fn_x2=fp4))
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.quantization.prepared_linear_input",
        SimpleNamespace(PreparedLinearInput=lambda q, scale, dtype: (q, scale, dtype)),
    )
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    packed = torch.zeros(2, 32, dtype=torch.uint8)
    scale = torch.ones(2, 1, 2, dtype=torch.uint8)
    op = Mock(return_value=(packed, scale))
    monkeypatch.setattr(torch.ops.npu, "npu_swiglu_mx_quant", op, raising=False)
    q, actual_scale, dtype = MXSwiGLU(fmt=MXFormat.MXFP4)(x)
    assert q is packed and actual_scale is scale and dtype == x.dtype
    op.assert_called_once_with(
        x, activate_left=True, swiglu_mode=0, dst_type=fp4, round_mode="round", scale_alg=0
    )


def _decoder() -> Any:
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer

    def norm() -> Any:
        return Mock(
            spec=RMSNorm,
            weight=torch.nn.Parameter(torch.ones(64)),
            variance_epsilon=1e-6,
            bias=None,
            training=False,
        )

    def linear() -> Any:
        method = SimpleNamespace(dynamic_mx_quant_scale_alg=0)
        return SimpleNamespace(
            tp_size=1,
            input_size_per_partition=64,
            quant_method=SimpleNamespace(quant_method=method),
        )

    return Mock(
        spec=Qwen3DecoderLayer,
        input_layernorm=norm(),
        post_attention_layernorm=norm(),
        self_attn=SimpleNamespace(qkv_proj=linear()),
        mlp=SimpleNamespace(
            gate_up_proj=linear(), down_proj=linear(), act_fn=Mock(spec=SiluAndMul, training=False)
        ),
    )


@pytest.mark.parametrize("fmt", list(MXFormat))  # type: ignore[misc]
def test_qwen3_fusion_sites(monkeypatch: pytest.MonkeyPatch, fmt: MXFormat) -> None:
    layer = _decoder()
    if fmt is MXFormat.MXFP4:
        monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(float4_e2m1fn_x2=object()))
    weight = layer.input_layernorm.weight
    model = Mock()
    model.modules.return_value = [torch.nn.Identity(), layer]
    qwen3.apply_fusions(model, fmt)
    assert isinstance(layer.input_layernorm, MXRMSNorm)
    assert isinstance(layer.post_attention_layernorm, MXRMSNorm)
    assert isinstance(layer.mlp.act_fn, MXSwiGLU)
    assert layer.input_layernorm.weight is weight
    for op in (layer.input_layernorm, layer.post_attention_layernorm, layer.mlp.act_fn):
        assert op.fmt is fmt and not op.training


def test_ineligible_sites_keep_original_modules() -> None:
    layer = _decoder()
    layer.input_layernorm.bias = torch.ones(64)
    layer.mlp.gate_up_proj.tp_size = 2
    layer.mlp.down_proj.input_size_per_partition = 63
    norm, post, act = layer.input_layernorm, layer.post_attention_layernorm, layer.mlp.act_fn
    model = Mock()
    model.modules.return_value = [layer]
    qwen3.apply_fusions(model, MXFormat.MXFP8)
    assert layer.input_layernorm is norm
    assert layer.post_attention_layernorm is post
    assert layer.mlp.act_fn is act


def test_scale_algorithm_fallback_is_local() -> None:
    layer = _decoder()
    layer.mlp.down_proj.quant_method.quant_method.dynamic_mx_quant_scale_alg = 1
    original = layer.mlp.act_fn
    model = Mock()
    model.modules.return_value = [layer]
    qwen3.apply_fusions(model, MXFormat.MXFP8)
    assert layer.mlp.act_fn is original
    assert isinstance(layer.input_layernorm, MXRMSNorm)
