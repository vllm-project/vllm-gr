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


@pytest.mark.parametrize(("width", "max_tokens"), [(1, 2), (4, 3), (20, 8)])  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_ordered_replay_matches_native_branches(width: int, max_tokens: int) -> None:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )

    torch.manual_seed(55)
    heads, dim = 16, 128
    channels = 3 * heads * dim

    def rand(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, device="cuda") * 0.25).bfloat16()

    conv = rand(3, 3, channels)
    state = torch.randn((3, heads, dim, dim), device="cuda")
    weight = rand(channels, 4)
    layer = SimpleNamespace(
        kv_cache=(conv if width == 4 else conv.transpose(1, 2), state),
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
    slots = torch.arange(1, width + 1, device="cuda", dtype=torch.int32)
    parents = torch.zeros((1, max_tokens, width), device="cuda", dtype=torch.int32)
    previous: list[torch.Tensor] = []
    for step in range(max_tokens - 1):
        active = torch.ones_like(parents[:, 0], dtype=torch.bool)
        if width >= 4 and step % 2 == 0:
            active[:, 3::4] = False
        if step:
            # Duplicate parent 2, move parent 0 and re-activate padded lanes.
            parents[0, step, :3] = torch.tensor([2, 2, 0], device="cuda")
            parents[:, step].masked_fill_(~active, -1)
        history = ancestors(parents, active, previous)
        adapter.prepare(active, history, max_tokens)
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
                original[step][active] = log[step][active]
            assert torch.equal(log, original)

        # Each reference branch owns a full matrix and a private conv queue.
        # Select direct parents only, independent of the replay ancestry walk.
        indices = parents[0, step].long() + 1 if step else slots.long().fill_(2)
        rows = torch.cat((indices.new_zeros(1), indices))
        state = state.index_select(0, rows)
        conv = conv.index_select(0, rows)
        prior = state[1:][active[0]]
        mixed = causal_conv1d_update(
            inputs,
            conv.transpose(1, 2),
            weight,
            None,
            "silu",
            conv_state_indices=slots,
            validate_data=False,
        )
        expected = torch.empty_like(actual)
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            scale=dim**-0.5,
            initial_state=state,
            out=expected.unsqueeze(1),
            ssm_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(actual[active[0]], expected[active[0]], atol=0, rtol=0)
        if step < max_tokens - 2:
            assert torch.equal(records.raw[step][active], raw[active[0]])
            # Compare the FP32 update directly, before rounding the output to BF16.
            reconstructed = torch.addcmul(
                prior * records.decay[step][active][..., None, None],
                records.delta[step][active][..., None],
                records.key[step][active][..., None, :],
            )
            torch.testing.assert_close(reconstructed, state[1:][active[0]], atol=0, rtol=0)
        previous.append(active)
    torch.testing.assert_close((adapter.state, adapter.conv), snapshot, rtol=0, atol=0)
