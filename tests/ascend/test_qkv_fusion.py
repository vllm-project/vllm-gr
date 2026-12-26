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


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "tokens,steps,q_heads,kv_heads",
    [
        (32, 1, 16, 8),
        (128, 2, 16, 8),
        (512, 3, 16, 8),
        (33, 2, 16, 8),
        (32, 2, 12, 4),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])  # type: ignore[misc]
def test_sid_qkv_matches_outputs_and_only_writes_live_slot(
    tokens: int, steps: int, q_heads: int, kv_heads: int, dtype: torch.dtype
) -> None:
    from types import SimpleNamespace

    pytest.importorskip("torch_npu")
    from vllm_gr.platforms.npu.runtime import is_a2_soc

    if not torch.npu.is_available() or not is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("Requires an Ascend A2 device")
    from vllm_gr.platforms.npu.ops.qkv_kernel import fused_qkv_rmsnorm_rope
    from vllm_gr.platforms.npu.sid_capture import DecodeBindings, bind_decode

    torch.manual_seed(37)
    x = torch.randn((tokens, (q_heads + 2 * kv_heads) * 128), device="npu", dtype=dtype)
    qw, kw = x.new_empty(128).normal_(), x.new_empty(128).normal_()
    cache = x.new_empty((512, 128)).normal_()
    pos = torch.randint(0, 512, (tokens,), device="npu")
    args = (x, qw, kw, cache, pos, q_heads * 128, kv_heads * 128, 1e-6)
    expected = fused_qkv_rmsnorm_rope(*args)
    layer = SimpleNamespace(
        attn=SimpleNamespace(layer_name="a"),
        q_norm=SimpleNamespace(weight=qw),
        k_norm=SimpleNamespace(weight=kw),
    )
    bank = x.new_full((2, 1, tokens, kv_heads, steps, 128), -91)
    md = SimpleNamespace(
        suffix_caches={"a": tuple(bank.unbind())},
        step_tensor=torch.ones(1, device="npu", dtype=torch.int32),
        beam_slots=torch.zeros(1, device="npu", dtype=torch.int32),
    )
    binding = DecodeBindings.from_model(SimpleNamespace(modules=lambda: [layer]), md)
    for step in (0, *range(1, steps + 1), steps + 1):
        md.step_tensor.fill_(step)
        bank.fill_(-91)
        with bind_decode(binding):
            actual = fused_qkv_rmsnorm_rope(*args)
        for left, right in zip(actual, expected, strict=True):
            assert torch.equal(left, right)
        # Odd sizes use the standard unbound path when a tile is incomplete.
        assert binding.consume("a", *actual) == (tokens != 33)
        reference = torch.full_like(bank, -91)
        if tokens != 33 and 1 <= step <= steps:
            for dst, src in zip(reference, expected[1:], strict=True):
                dst[..., step - 1, :].copy_(src.view(1, tokens, kv_heads, 128))
        assert torch.equal(bank, reference)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])  # type: ignore[misc]
def test_qkv_pattern_matches_observed_npugraph_ex_chain(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The actual vendor post-grad artifact uses npu_rms_norm getitem(0),
    # two reshapes per branch, npu_mrope default NeoX, and downstream
    # attention-head reshapes. These are the observed operator targets.
    import sys

    import torch_npu  # register actual meta schemas, no NPU allocation
    from torch._inductor.pattern_matcher import PatternMatcherPass
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm_gr.platforms.npu.qkv_fusion import (
        QkNormRopeFusionPass,
        _trace_qkv_pattern,
        apply_qkv_patterns,
        register_qkv_pattern,
    )

    del torch_npu

    def emitted(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cache: torch.Tensor,
        positions: torch.Tensor,
        *,
        neox: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = qkv.shape[0]
        q, k, v = qkv.split([2048, 1024, 1024], dim=-1)
        q_norm = torch.ops.npu.npu_rms_norm.default(q.view(tokens, -1, 128), q_weight.detach())[
            0
        ].reshape(tokens, 2048)
        k_norm = torch.ops.npu.npu_rms_norm.default(k.view(tokens, -1, 128), k_weight.detach())[
            0
        ].reshape(tokens, 1024)
        if neox:
            q_out, k_out = torch.ops.npu.npu_mrope.default(
                positions,
                q_norm.reshape(tokens, -1),
                k_norm.reshape(tokens, -1),
                cache,
                128,
                mrope_section=[0, 0, 0],
            )
        else:
            q_out, k_out = torch.ops.npu.npu_mrope.default(
                positions,
                q_norm.reshape(tokens, -1),
                k_norm.reshape(tokens, -1),
                cache,
                128,
                mrope_section=[0, 0, 0],
                rotary_mode="interleaved",
            )
        return q_out.reshape(-1, 16, 128), k_out.reshape(-1, 8, 128), v.reshape(-1, 8, 128)

    with FakeTensorMode():
        patterns = PatternMatcherPass(pass_name="test_gr_ascend_qk_norm_rope")
        register_qkv_pattern(patterns, 2048, 1024, 1e-6, dtype, torch.device("cpu"))
        inputs = [
            torch.empty((7, 4096), dtype=dtype),
            torch.empty((128,), dtype=dtype),
            torch.empty((128,), dtype=dtype),
            torch.empty((1024, 128), dtype=dtype),
            torch.empty((7,), dtype=torch.long),
        ]
        gm = _trace_qkv_pattern(lambda *args: emitted(*args), inputs)
        assert apply_qkv_patterns(patterns, gm.graph) == 1
        gm.graph.lint()
        targets = [node.target for node in gm.graph.nodes]
        assert targets.count(torch.ops.vllm.gr_ascend_qkv_rmsnorm_rope.default) == 1
        assert torch.ops.npu.npu_rms_norm.default not in targets
        assert torch.ops.npu.npu_mrope.default not in targets

        def interleaved(*args: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return emitted(*args, neox=False)

        # Missing Ascend Triton is only fatal when the real FX graph matches.
        fusion = object.__new__(QkNormRopeFusionPass)
        fusion.patterns = patterns
        monkeypatch.setitem(sys.modules, "vllm_gr.platforms.npu.ops.qkv_kernel", None)

        other = _trace_qkv_pattern(interleaved, inputs)
        fusion(other.graph)
        assert fusion.matched_count == 0

        matched = _trace_qkv_pattern(lambda *args: emitted(*args), inputs)
        with pytest.raises(RuntimeError, match="Ascend QKV fusion requires Triton-Ascend"):
            fusion(matched.graph)
        assert fusion.matched_count == 1
