# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare ordered GDN replay to independent native packed states on CUDA."""

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.ops.cuda.onela import ancestors
from vllm_gr.v1.worker.cuda.onela_backend import OneLALayer

pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.l2,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


@pytest.mark.parametrize(  # type: ignore[misc]
    "widths", [(1, 1), (4, 4, 4), (20,) * 8, (20, 8, 16), (4, 20, 8, 16, 4), (1000, 4, 4)]
)
@torch.inference_mode()  # type: ignore[misc]
def test_ordered_replay_matches_native_branches(widths: tuple[int, ...]) -> None:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )

    torch.manual_seed(55)
    capacity, max_tokens = max(widths), len(widths)
    dynamic = len(set(widths)) > 1
    heads, dim = 16, 128
    channels = 3 * heads * dim

    def rand(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, device="cuda") * 0.25).bfloat16()

    conv = rand(3, 3, channels)
    state = torch.randn((3, heads, dim, dim), device="cuda")
    weight = rand(channels, 4)
    layer = SimpleNamespace(
        kv_cache=(conv if capacity == 4 else conv.transpose(1, 2), state),
        conv1d=SimpleNamespace(weight=weight.unsqueeze(1), bias=None),
        A_log=rand(heads).float(),
        dt_bias=rand(heads),
        enable_fused_gdn_spec_decode=False,
        gqa_interleaved_layout=False,
        beta_scale=1.0,
        activation="silu",
    )
    adapter = OneLALayer(layer, torch.tensor([2], device="cuda"))
    snapshot = adapter.state.clone(), adapter.conv.clone()
    parents = torch.zeros((1, max_tokens, widths[0]), device="cuda", dtype=torch.int32)
    previous: list[torch.Tensor] = []
    for step, width in enumerate(widths[:-1]):
        active = torch.ones((1, width), device="cuda", dtype=torch.bool)
        if width == 1000:
            active.zero_()
            active[:, [0, 2, -1]] = True
        elif width >= 4 and step % 2 == 0:
            active[:, 3::4] = False
        if step:
            # Duplicate an earlier parent and re-activate padded lanes.
            source = 999 if widths[step - 1] == 1000 else 2
            selected = torch.zeros(width, device="cuda", dtype=torch.long)
            selected[:3] = torch.tensor([source, source, 0], device="cuda")
            if dynamic:
                parents = parents.index_select(2, selected)
            parents[0, step].copy_(selected)
            parents[:, step].masked_fill_(~active, -1)
        history = ancestors(parents, active, previous, by_path=dynamic)
        adapter.prepare(active, history, max_tokens, capacity)
        records = adapter.records
        assert records is not None and records.raw.size(0) == max_tokens - 2
        logs = (records.raw, records.decay, records.delta, records.key)
        if step == 0:
            for log in logs:
                log.fill_(17)
        before = [log.clone() for log in logs]
        # Model projections supply slices with nontrivial row strides.
        raw = rand(width, channels + heads * dim)[:, :channels]
        b, a = rand(width, 2 * heads).chunk(2, dim=1)
        inputs = raw.clone()
        actual = raw.new_empty((width, heads, dim))
        adapter._forward_core(raw, b, a, actual)
        assert torch.equal(raw, inputs)
        assert not actual[~active[0]].count_nonzero()
        for log, original in zip(logs, before, strict=True):
            if step < max_tokens - 2:
                original[step, :, :width][active] = log[step, :, :width][active]
            assert torch.equal(log, original)

        # Each reference branch owns a full matrix and a private conv queue.
        # Select direct parents only, independent of the replay ancestry walk.
        # Compact the reference to its live rows, even at W=1000.
        if step:
            slot_map = previous[-1][0].long().cumsum(0)
            indices = slot_map[parents[0, step][active[0]].long()]
        else:
            indices = torch.full_like(raw[active[0], 0], 2, dtype=torch.long)
        slots = torch.arange(1, indices.numel() + 1, device="cuda", dtype=torch.int32)
        rows = torch.cat((indices.new_zeros(1), indices))
        state = state.index_select(0, rows)
        conv = conv.index_select(0, rows)
        prior = state[1:].clone()
        mixed = causal_conv1d_update(
            inputs[active[0]],
            conv.transpose(1, 2),
            weight,
            None,
            "silu",
            conv_state_indices=slots,
            validate_data=False,
        )
        expected = torch.empty_like(actual[active[0]])
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed,
            a=a[active[0]],
            b=b[active[0]],
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            scale=dim**-0.5,
            initial_state=state,
            out=expected.unsqueeze(1),
            ssm_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(actual[active[0]], expected, atol=0, rtol=0)
        if step < max_tokens - 2:
            assert torch.equal(records.raw[step, :, :width][active], raw[active[0]])
            # Compare the FP32 update directly, before rounding the output to BF16.
            reconstructed = torch.addcmul(
                prior * records.decay[step, :, :width][active][..., None, None],
                records.delta[step, :, :width][active][..., None],
                records.key[step, :, :width][active][..., None, :],
            )
            torch.testing.assert_close(reconstructed, state[1:], atol=0, rtol=0)
        previous.append(active)
    torch.testing.assert_close((adapter.state, adapter.conv), snapshot, rtol=0, atol=0)
