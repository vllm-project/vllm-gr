# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check the Dense GDN delta bank against independent full-state CANN updates."""

import pytest
import torch

from tests.helpers.npu import require_ascend_950

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


def _inputs(rows: int, rng: torch.Generator) -> tuple[torch.Tensor, ...]:
    def normalized() -> torch.Tensor:
        x = torch.randn(rows, 16, 128, generator=rng).bfloat16().float()
        return (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)).bfloat16()

    q, k = normalized(), normalized()
    v = torch.randn(rows, 16, 128, generator=rng).bfloat16()
    g = -torch.nn.functional.softplus(torch.randn(rows, 16, generator=rng))
    beta = torch.randn(rows, 16, generator=rng).sigmoid().bfloat16()
    return tuple(t.to("npu") for t in (q, k, v, g, beta))


def _native(inputs: tuple[torch.Tensor, ...], state: torch.Tensor) -> torch.Tensor:
    import torch_npu

    q, k, v, g, beta = inputs
    slots = torch.arange(len(q), device=q.device, dtype=torch.int32)
    return torch_npu.npu_recurrent_gated_delta_rule(
        q,
        k,
        v,
        state,
        g=g,
        beta=beta,
        actual_seq_lengths=torch.ones_like(slots),
        ssm_state_indices=slots,
        scale=128**-0.5,
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    "order",
    [
        pytest.param([i for i in range(4) for _ in range(4)], id="grouped"),
        pytest.param([3, 0, 2, 1] * 4, id="interleaved"),
        pytest.param([2**32 + 1, 1, 3 - 2**32, 3, -1, 4, 0], id="bounds-scalar"),
        pytest.param([2**32 + 1, 1, 3 - 2**32, 3, -1, 4, 0, 3] * 2, id="bounds-tiled"),
    ],
)
def test_dense_gdn_replays_private_parent_states(order: list[int]) -> None:
    require_ascend_950()

    from vllm_gr.platforms.npu.ops.gdn_kernel import delta_decode

    rng = torch.Generator().manual_seed(42)
    prompt = (torch.randn(1, 16, 128, 128, generator=rng) * 0.125).bfloat16()
    shared = prompt.to("npu")
    first = _inputs(4, rng)
    # CANN writes a full, private BF16 matrix for each of the four D1 beams.
    full = shared.repeat(4, 1, 1, 1)
    expected = _native(first, full)
    roots = torch.zeros(4, dtype=torch.long, device=shared.device)
    actual, record = delta_decode(*first, shared, roots, step=0)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)
    assert record.prompt is shared and record.update.shape == (4, 16, 128)
    assert torch.equal(shared.cpu(), prompt)
    saved = tuple(t.cpu() for t in record)

    # Invalid int64 indices must route to row zero even when their low bits
    # select a valid sibling. Exercise the scalar and eight-beam tile paths.
    children = torch.stack([full[i if 0 <= i < len(full) else 0] for i in order])
    parents = torch.tensor(order, device=shared.device, dtype=torch.long)
    second = _inputs(len(order), rng)
    target = _native(second, children)
    result, final = delta_decode(*second, record, parents, step=1)
    torch.testing.assert_close(result.cpu(), target.cpu(), atol=0, rtol=0)
    assert final is record
    for tensor, original in zip(record, saved, strict=True):
        assert torch.equal(tensor.cpu(), original)


def test_dense_gdn_rejects_invalid_inputs() -> None:
    require_ascend_950()
    from vllm_gr.platforms.npu.ops.gdn_kernel import delta_decode

    inputs = _inputs(4, torch.Generator().manual_seed(42))
    prompt = torch.zeros(1, 16, 128, 128, dtype=torch.bfloat16, device="npu")
    parents = torch.zeros(4, dtype=torch.long, device="npu")
    with pytest.raises(ValueError, match="requires NPU"):
        delta_decode(*(t.cpu() for t in inputs), prompt.cpu(), parents.cpu(), step=0)
    with pytest.raises(ValueError, match="step 1"):
        delta_decode(*inputs, prompt, parents, step=1)
    q, k, v, g, beta = inputs
    with pytest.raises(ValueError, match="input layout"):
        delta_decode(q[:, :8], k[:, :8], v, g, beta, prompt, parents, step=0)
    small = [t[..., :64].contiguous() for t in (q, k, v)]
    with pytest.raises(ValueError, match="input layout"):
        delta_decode(*small, g, beta, prompt[..., :64, :64].contiguous(), parents, step=0)
    # A singleton view can carry an oversized stride without allocating a large tensor.
    wide = q[:1].as_strided((1, 16, 128), (2**31, 128, 1))
    with pytest.raises(ValueError, match="input layout"):
        delta_decode(wide, k[:1], v[:1], g[:1], beta[:1], prompt, parents[:1], step=0)
    for invalid in (parents[:-1], parents.int(), parents.cpu(), parents.repeat(2)[::2]):
        with pytest.raises(ValueError, match="input layout"):
            delta_decode(*inputs, prompt, invalid, step=0)
    _, record = delta_decode(*inputs, prompt, parents, step=0)
    with pytest.raises(ValueError, match="three-dimensional"):
        delta_decode(*inputs, record._replace(update=record.update[0]), parents, step=1)
