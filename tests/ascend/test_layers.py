# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native IR/OOT registration and TorchNPU dense-layer numerical contracts."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_dense_layer_registration() -> None:
    # Registration is process-global; keep it out of the other host tests.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['_check_dense_layer_registration']()",
            __file__,
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
        timeout=120,
    )


def _check_dense_layer_registration() -> None:
    from vllm import ir
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.model_executor.custom_op import op_registry_oot

    from vllm_gr.platforms.npu.ops import register_model_ops
    from vllm_gr.platforms.npu.platform import AscendPlatform

    register_model_ops("qwen3")
    AscendPlatform.import_ir_kernels()
    from vllm_gr.platforms.npu.ops import layers

    priority = AscendPlatform.get_default_ir_op_priority(None)
    assert priority.rms_norm == priority.fused_add_rms_norm == [layers.IR_PROVIDER, "native"]
    assert ir.ops.rms_norm.impls[layers.IR_PROVIDER].impl_fn is layers.ascend_rms_norm.impl_fn
    assert (
        ir.ops.fused_add_rms_norm.impls[layers.IR_PROVIDER].impl_fn
        is layers.ascend_fused_add_rms_norm.impl_fn
    )
    assert op_registry_oot["SiluAndMul"] is layers.AscendSiluAndMul
    assert op_registry_oot["RotaryEmbedding"] is layers.AscendRotaryEmbedding

    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16)
    weight = SimpleNamespace(dtype=torch.bfloat16)
    assert layers._supports_rms_norm(x, weight, 1e-6)
    assert layers._supports_fused_add_rms_norm(x, x, weight, 1e-6)
    assert not layers._supports_rms_norm(x, weight, 1e-6, variance_size=64)
    assert not layers._supports_rms_norm(x, None, 1e-6)
    config = SimpleNamespace(compilation_config=CompilationConfig(custom_ops=["none"]))
    with set_current_vllm_config(config):
        _check_qwen35_partial_rope()


def _check_qwen35_partial_rope() -> None:
    from vllm.model_executor.layers.rotary_embedding import get_rope

    from vllm_gr.platforms.npu.ops.layers import AscendRotaryEmbedding

    positions = torch.tensor([1, 31, 127])
    generator = torch.Generator().manual_seed(42)
    q, k = (torch.randn(3, heads * 256, generator=generator) for heads in (8, 2))
    for wrapper in (False, True):
        # The text checkpoint drops M-RoPE fields. The language-only wrapper
        # keeps them but also uses a single sequence of text positions.
        params: dict[str, object] = {"partial_rotary_factor": 0.25, "rope_theta": 10_000_000}
        if wrapper:
            params.update(mrope_section=[11, 11, 10], mrope_interleaved=True)
        rope = get_rope(256, 128, rope_parameters=params, dtype=torch.float32)
        if wrapper:
            actual = rope.forward_native(positions, q, k)
        else:
            actual = AscendRotaryEmbedding.forward_oot(rope, positions, q, k)
        cos, sin = rope.cos_sin_cache[positions, None].chunk(2, -1)
        for source, result in zip((q, k), actual, strict=True):
            assert result is not None
            source, result = source.view(3, -1, 256), result.view(3, -1, 256)
            x, y = source[..., :64].chunk(2, -1)
            rotated = torch.cat((x * cos - y * sin, y * cos + x * sin), dim=-1)
            torch.testing.assert_close(result[..., :64], rotated)
            assert torch.equal(result[..., 64:], source[..., 64:])


def _rms_reference(x: torch.Tensor, weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    x = x.float()
    normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
    return (normalized.to(dtype) * weight).to(dtype)


def _rotary_reference(
    x: torch.Tensor, positions: torch.Tensor, cache: torch.Tensor
) -> torch.Tensor:
    rows = x.shape[0]
    x = x.view(rows, -1, 128).float()
    cos, sin = cache[positions].float().chunk(2, dim=-1)
    cos = torch.cat((cos, cos), dim=-1)[:, None, :]
    sin = torch.cat((sin, sin), dim=-1)[:, None, :]
    low, high = x.chunk(2, dim=-1)
    rotated = torch.cat((-high, low), dim=-1)
    return (x * cos + rotated * sin).reshape(rows, -1)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_dense_layers_against_cpu_reference(dtype: torch.dtype) -> None:
    import torch_npu  # noqa: F401
    from vllm import ir

    from vllm_gr.platforms.npu.ops import layers

    if not torch.npu.is_available():
        pytest.skip("Ascend device is required")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    random = torch.Generator().manual_seed(23)
    x = (torch.randn(7, 8, 128, generator=random) * 0.4).to(dtype)
    w = (torch.randn(128, generator=random) * 0.1 + 1).to(dtype)
    a = (torch.randn(7, 2048, generator=random) * 0.4).to(dtype)
    residual = (torch.randn(a.shape, generator=random) * 0.4).to(dtype)
    w2 = (torch.randn(2048, generator=random) * 0.1 + 1).to(dtype)
    eps = 1e-6
    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (2e-3, 2e-3)

    with ir.ops.rms_norm.set_priority([layers.IR_PROVIDER, "native"]):
        nx, nw = x.to(device), w.to(device)
        assert ir.ops.rms_norm.dispatch(nx, nw, eps).provider == layers.IR_PROVIDER
        actual = ir.ops.rms_norm(nx, nw, eps)
    torch.testing.assert_close(actual.cpu(), _rms_reference(x, w, dtype), rtol=rtol, atol=atol)

    with ir.ops.fused_add_rms_norm.set_priority([layers.IR_PROVIDER, "native"]):
        na, nr, nw2 = a.to(device), residual.to(device), w2.to(device)
        assert ir.ops.fused_add_rms_norm.dispatch(na, nr, nw2, eps).provider == layers.IR_PROVIDER
        actual, actual_residual = ir.ops.fused_add_rms_norm.maybe_inplace(na, nr, nw2, eps)
    summed = a.float() + residual.float()
    torch.testing.assert_close(
        actual.cpu(), _rms_reference(summed, w2, dtype), rtol=rtol, atol=atol
    )
    torch.testing.assert_close(actual_residual.cpu(), summed.to(dtype), rtol=0, atol=0)

    gate_up = (torch.randn(7, 2 * 6144, generator=random) * 0.3).to(dtype)
    gate, up = gate_up.float().chunk(2, dim=-1)
    actual = layers.AscendSiluAndMul.forward_oot(None, gate_up.to(device))
    torch.testing.assert_close(actual.float().cpu(), F.silu(gate) * up, rtol=rtol, atol=atol)

    positions = torch.tensor([0, 1, 31, 257, 64, 256, 17], dtype=torch.long)
    q = torch.randn(7, 16 * 128, generator=random).to(dtype)
    k = torch.randn(7, 8 * 128, generator=random).to(dtype)
    freq = 1000000 ** (-torch.arange(0, 128, 2).float() / 128)
    angles = torch.arange(512).float()[:, None] * freq[None, :]
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(dtype)
    cache_npu = cache.to(device)
    rope = SimpleNamespace(
        head_size=128,
        rotary_dim=128,
        is_neox_style=True,
        _match_cos_sin_cache_dtype=lambda tensor: cache_npu,
    )
    actual_q, actual_k = layers.AscendRotaryEmbedding.forward_oot(
        rope, positions.to(device), q.to(device), k.to(device)
    )
    torch.testing.assert_close(
        actual_q.float().cpu(), _rotary_reference(q, positions, cache), rtol=rtol, atol=atol
    )
    torch.testing.assert_close(
        actual_k.float().cpu(), _rotary_reference(k, positions, cache), rtol=rtol, atol=atol
    )
