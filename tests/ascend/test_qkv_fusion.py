# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project


from __future__ import annotations

import pytest
import torch


def _cpu_reference(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = qkv.cpu().split([q_size, kv_size, kv_size], dim=-1)
    cos, sin = cache.cpu().index_select(0, positions.cpu()).float().chunk(2, dim=-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

    def transform(x: torch.Tensor, weight: torch.Tensor, width: int) -> torch.Tensor:
        heads = x.reshape(x.shape[0], width // 128, 128).float()
        normalized = (
            heads * (heads.square().mean(-1, keepdim=True) + eps).rsqrt() * weight.cpu().float()
        ).to(qkv.dtype)
        left, right = normalized.float().chunk(2, dim=-1)
        return (
            torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
            .to(qkv.dtype)
            .reshape(x.shape)
        )

    return transform(q, q_weight, q_size), transform(k, k_weight, kv_size), v


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_fused_qkv_fake_contract() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    import vllm_gr.platforms.npu.qkv_fusion  # noqa: F401 - registers the fake implementation

    with FakeTensorMode():
        qkv = torch.empty((64, 4096), dtype=torch.bfloat16)
        q_weight = torch.empty((128,), dtype=qkv.dtype)
        k_weight = torch.empty_like(q_weight)
        cache = torch.empty((1024, 128), dtype=qkv.dtype)
        positions = torch.empty((64,), dtype=torch.long)
        q, k, v = torch.ops.vllm.gr_ascend_qkv_rmsnorm_rope(
            qkv, q_weight, k_weight, cache, positions, 2048, 1024, 1e-6
        )
        assert (q.shape, k.shape, v.shape) == (
            torch.Size([64, 2048]),
            torch.Size([64, 1024]),
            torch.Size([64, 1024]),
        )
        assert q.dtype == k.dtype == v.dtype == qkv.dtype
        assert q.device == k.device == v.device == qkv.device


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])  # type: ignore[misc]
@pytest.mark.parametrize("tokens", [1, 64, 514, 640])  # type: ignore[misc]
def test_fused_qkv_one_rec_geometry(dtype: torch.dtype, tokens: int) -> None:
    import torch_npu

    import vllm_gr.platforms.npu.qkv_fusion  # noqa: F401 - registers the real NPU operator

    if not torch.npu.is_available():
        pytest.skip("NPU required")
    torch.manual_seed(0)
    device = torch.device("npu")
    q_size, kv_size, eps = 2048, 1024, 1e-6
    qkv = torch.randn((tokens, q_size + 2 * kv_size), dtype=dtype, device=device)
    q_weight = torch.randn((128,), dtype=dtype, device=device)
    k_weight = torch.randn_like(q_weight)
    # Actual RoPE-style cache, not random independent cos/sin values.
    phase = torch.randn((1024, 64), dtype=torch.float32)
    cache = torch.cat((phase.cos(), phase.sin()), dim=-1).to(device=device, dtype=dtype)
    positions = torch.randint(0, cache.shape[0], (tokens,), dtype=torch.long, device=device)
    fused = torch.ops.vllm.gr_ascend_qkv_rmsnorm_rope(
        qkv, q_weight, k_weight, cache, positions, q_size, kv_size, eps
    )
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = torch_npu.npu_rms_norm(q.view(tokens, 16, 128), q_weight, eps)[0].view(q.shape)
    k = torch_npu.npu_rms_norm(k.view(tokens, 8, 128), k_weight, eps)[0].view(k.shape)
    q_ref, k_ref = torch_npu.npu_mrope(
        positions,
        q.contiguous(),
        k.contiguous(),
        cache,
        128,
        mrope_section=[0, 0, 0],
        rotary_mode="half",
        cache_mode="default",
    )
    torch.npu.synchronize()
    cpu = _cpu_reference(qkv, q_weight, k_weight, cache, positions, q_size, kv_size, eps)

    # Upstream A2 BF16 fused-kernel oracle uses atol=.05, rtol=.005.
    # FP16 has eight times smaller machine epsilon; tighten proportionally.
    tolerance_scale = torch.finfo(dtype).eps / torch.finfo(torch.bfloat16).eps
    tolerance = {"atol": 0.05 * tolerance_scale, "rtol": 0.005 * tolerance_scale}
    for actual, native, reference in zip(fused[:2], (q_ref, k_ref), cpu[:2]):
        assert actual.dtype == dtype and actual.shape == native.shape
        if dtype == torch.float16:
            torch.testing.assert_close(actual, native, atol=0, rtol=0)
        else:
            torch.testing.assert_close(actual.float(), native.float(), **tolerance)
        torch.testing.assert_close(actual.float().cpu(), reference.float(), **tolerance)
    torch.testing.assert_close(fused[2], v, atol=0, rtol=0)
