# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise OneLA GDN Decode against independent recurrent states on CUDA."""

from __future__ import annotations

import pytest
import torch

# vLLM's FLA import queries device zero before pytest evaluates skipif.
CUDA_AVAILABLE = torch.cuda.is_available()
if CUDA_AVAILABLE:
    from vllm_gr.ops.cuda.onela_conv import onela_conv1d
    from vllm_gr.ops.cuda.onela_gdn import OneLAHistory, onela_gdn_decode

pytestmark = [
    pytest.mark.l2,
    pytest.mark.gpu_test,
    pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required"),
]


def _rand(*shape: int) -> torch.Tensor:
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def _history(
    steps: int, batch: int, capacity: int, hk: int = 16, hv: int = 16, k: int = 128, v: int = 128
) -> OneLAHistory:
    shape = (steps, batch, capacity)
    return OneLAHistory(
        torch.full((*shape, 2 * hk * k + hv * v), 17, device="cuda", dtype=torch.bfloat16),
        torch.full((*shape, hv), 17.0, device="cuda"),
        torch.full((*shape, hv, v), 17.0, device="cuda"),
        torch.full((*shape, hk, k), 17.0, device="cuda"),
    )


def _native_decode(
    prior: torch.Tensor,
    mixed: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    rate: torch.Tensor,
    bias: torch.Tensor,
    slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.third_party.flash_linear_attention.ops import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )

    # Native Decode mutates one private state per child. Slot zero is reserved.
    native = torch.cat((prior[:1], prior))
    out = mixed.new_empty(prior.shape[:-1])
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=mixed,
        a=a,
        b=b,
        A_log=rate,
        dt_bias=bias,
        scale=prior.size(-1) ** -0.5,
        initial_state=native,
        out=out.unsqueeze(1),
        ssm_state_indices=slots,
        use_qk_l2norm_in_kernel=True,
    )
    return out, native[1:]


@pytest.mark.parametrize(  # type: ignore[misc]
    "hk,hv,k,v,widths",
    [
        (16, 16, 128, 128, (1,)),
        (16, 16, 128, 128, (20, 20)),
        (16, 16, 128, 128, (33, 31, 33)),  # Two requests cross the 64-row tile boundary twice.
        (16, 32, 128, 128, (37, 31, 37)),
        (3, 12, 128, 128, (7, 3, 11)),
        (2, 6, 64, 96, (4, 2, 4, 3, 5, 2, 1)),
        (1, 2, 80, 65, (3, 5, 1)),
        (4, 8, 128, 128, (2, 4, 3, 5, 2, 6, 1, 3)),
    ],
)
def test_replay(hk: int, hv: int, k: int, v: int, widths: tuple[int, ...]) -> None:
    """Follow direct parents with private matrices, including duplicate children."""
    torch.manual_seed(2026)
    batch = 2
    channels = 2 * hk * k + hv * v
    state = torch.randn(batch, hv, v, k, device="cuda") * 0.125
    snapshot = state.clone()
    rate, bias = _rand(hv).float(), _rand(hv)
    records = _history(len(widths) - 1, batch, max(widths[:-1], default=0), hk, hv, k, v)
    requests = torch.arange(batch, device="cuda")[:, None]
    previous = state[:, None]
    paths = torch.empty((batch, 1, 0), device="cuda", dtype=torch.int32)
    for t, width in enumerate(widths):
        rows = batch * width
        parents = torch.randint(previous.size(1), (batch, width), device="cuda")
        parents[:, :2] = previous.size(1) - 1
        # The reference only follows this step's immediate parent.
        prior = previous[requests, parents].flatten(0, 1)
        if t:
            paths = torch.cat((paths[requests, parents], parents.int().unsqueeze(-1)), -1)
        else:
            paths = paths.expand(batch, width, 0)
        active = torch.ones(batch, width + 1, device="cuda", dtype=torch.bool)[:, :width]
        # Do not choose the masked row as a parent on a subsequent step.
        if t == len(widths) - 1 and width > 1:
            active[1, 0] = False
            paths[1, 0] = -1
        raw = _rand(rows, channels + hv * v)[:, :channels]
        # Vary row alignment to catch changes to the packed reduction order.
        mixed = _rand(rows, channels + t)[:, :channels]
        b, a = _rand(rows, 2 * hv).chunk(2, 1)
        out = mixed.new_empty(rows, hv, v)
        before = [x.clone() for x in records]
        onela_gdn_decode(state, mixed, raw, a, b, rate, bias, records, paths, active, out)

        slots = torch.arange(1, rows + 1, device="cuda", dtype=torch.int32)
        slots[~active.flatten()] = 0
        expected, native = _native_decode(prior, mixed, a, b, rate, bias, slots)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
        if t < len(widths) - 1:
            assert torch.equal(records.raw[t, :, :width].flatten(0, 1), raw)
            decay = records.decay[t, :, :width].flatten(0, 1)
            delta = records.delta[t, :, :width].flatten(0, 1)
            key = records.key[t, :, :width].flatten(0, 1)
            key = key.repeat_interleave(hv // hk, dim=1)
            restored = torch.addcmul(
                prior * decay[..., None, None], delta[..., None], key[..., None, :]
            )
            assert torch.equal(restored.view(torch.int32), native.view(torch.int32))
            for record, old in zip(records, before, strict=True):
                old[t, :, :width].copy_(record[t, :, :width])
        for record, old in zip(records, before, strict=True):
            assert torch.equal(record, old)
        assert torch.equal(state, snapshot)
        previous = native.unflatten(0, (batch, width))


def test_conv_gdn_replay() -> None:
    """Grow beyond the log capacity on the terminal step with repeated, reordered parents."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    torch.manual_seed(197)
    batch, hk, hv, dim = 2, 16, 32, 128
    channels = (2 * hk + hv) * dim
    state = torch.randn(batch, hv, dim, dim, device="cuda") * 0.125
    tail, weight = _rand(batch, 3, channels), _rand(channels, 4)
    rate, bias = _rand(hv).float(), _rand(hv)
    records = _history(1, batch, 3, hk, hv, dim, dim)
    requests = torch.arange(batch, device="cuda")[:, None]
    windows, matrices = tail[:, None], state[:, None]
    # Match the strided parent_history slice that excludes the Prefill root.
    history = torch.full((batch, 5, 3), -1, device="cuda", dtype=torch.int32)
    history[:, :, 1] = torch.tensor([[2, 0, 2, 1, 0], [1, 1, 0, 2, 0]], device="cuda")

    for step, width in enumerate((3, 5)):
        rows = batch * width
        paths = history[:, :width, 1 : step + 1]
        active = torch.ones(batch, width, device="cuda", dtype=torch.bool)
        raw, a, b = _rand(rows, channels), _rand(rows, hv), _rand(rows, hv)
        mixed = onela_conv1d(
            raw, weight, None, tail.transpose(1, 2), records.raw[:step], paths, active
        )
        out = raw.new_empty(rows, hv, dim)
        onela_gdn_decode(state, mixed, raw, a, b, rate, bias, records, paths, active, out)

        # Reorder private native windows and matrices without reading the OneLA log.
        parent = paths[:, :, 0] if step else torch.zeros_like(active, dtype=torch.long)
        window = windows[requests, parent].flatten(0, 1)
        prior = matrices[requests, parent].flatten(0, 1)
        scratch = torch.cat((window[:1], window))
        slots = torch.arange(1, rows + 1, device="cuda", dtype=torch.int32)
        native_mixed = causal_conv1d_update(
            raw.clone(), scratch.transpose(1, 2), weight, None, "silu", conv_state_indices=slots
        )
        assert torch.equal(mixed.view(torch.int16), native_mixed.view(torch.int16))
        expected, native = _native_decode(prior, native_mixed, a, b, rate, bias, slots)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
        windows = scratch[1:].unflatten(0, (batch, width))
        matrices = native.unflatten(0, (batch, width))


def test_masked_and_invalid_paths() -> None:
    records = _history(3, 2, 7)
    paths = torch.zeros(2, 4, 4, device="cuda", dtype=torch.long)[:, :, 1:3]
    paths[:, 0, 0] = -1
    paths[0, 1, 0] = 7
    paths[1, 1, 1] = 2**32 + 1
    active = torch.ones(2, 4, dtype=torch.bool, device="cuda")
    active[:, 0] = False
    state = torch.zeros(2, 16, 128, 128, device="cuda")
    mixed, raw = _rand(8, 6144), _rand(8, 6144)
    out = raw.new_empty(8, 16, 128)
    a, b, rate, bias = _rand(8, 16), _rand(8, 16), _rand(16).float(), _rand(16)
    onela_gdn_decode(state, mixed, raw, a, b, rate, bias, records, paths, active, out)
    assert not out[::4].count_nonzero()
    assert out[1::4].isnan().all()
    assert out.view(2, 4, 16, 128)[:, 2:].isfinite().all()
    for x in records:
        assert (x[:2] == 17).all() and (x[2, :, :2] == 17).all() and (x[2, :, 4:] == 17).all()
    assert torch.equal(records.raw[2, :, 2:4], raw.view(2, 4, -1)[:, 2:])


@pytest.mark.parametrize("hk,hv", [(16, 16), (16, 32)])  # type: ignore[misc]
def test_graph_replay(hk: int, hv: int) -> None:
    """Changing parents and masks in place must also change the replay's write set."""
    torch.manual_seed(89)
    width = 512
    channels = (2 * hk + hv) * 128
    state = torch.randn(1, hv, 128, 128, device="cuda")
    records = _history(2, 1, width, hk, hv)
    records.raw[0].normal_()
    records.decay[0].uniform_()
    records.delta[0].normal_()
    records.key[0].normal_()
    active = torch.ones(1, width, dtype=torch.bool, device="cuda")
    paths = torch.zeros(1, width, 1, dtype=torch.long, device="cuda")
    out = state.new_empty((width, hv, 128), dtype=torch.bfloat16)
    raw = _rand(width, channels)
    weight, tail = _rand(channels, 4), _rand(1, channels, 3)
    a, b, rate, bias = _rand(width, hv), _rand(width, hv), _rand(hv).float(), _rand(hv)

    def decode(history: OneLAHistory, dst: torch.Tensor) -> None:
        mixed = onela_conv1d(raw, weight, None, tail, history.raw[:1], paths, active)
        onela_gdn_decode(state, mixed, raw, a, b, rate, bias, history, paths, active, dst)

    decode(records, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode(records, out)
    for parent in (width - 1, 3):
        paths.fill_(parent)
        active[:, 1::2].logical_not_()
        raw.normal_()
        for x in records:
            x[1].fill_(17)
        expected = torch.empty_like(out)
        reference = OneLAHistory(*(x.clone() for x in records))
        decode(reference, expected)
        graph.replay()
        assert torch.equal(out, expected)
        for actual, wanted in zip(records, reference, strict=True):
            assert torch.equal(actual, wanted)


def test_reject_invalid_metadata() -> None:
    state = torch.empty(1, 16, 128, 128, device="cuda")
    mixed, raw = _rand(2, 6144), _rand(2, 6144)
    a, b, rate, bias = _rand(2, 16), _rand(2, 16), _rand(16).float(), _rand(16)
    records = _history(1, 1, 2)
    paths = torch.empty(1, 2, 0, device="cuda", dtype=torch.int32)
    active = torch.ones(1, 2, device="cuda", dtype=torch.bool)
    out = raw.new_empty(2, 16, 128)
    args = (state, mixed, raw, a, b, rate, bias, records, paths, active, out)
    for i, bad in (
        (0, state.bfloat16()),
        (0, state.transpose(-2, -1)),
        (1, mixed[:, :-1]),
        (1, _rand(2, 12288)[:, ::2]),
        (2, raw.float()),
        (3, a.cpu()),
        (7, _history(1, 1, 1)),
        (7, records._replace(key=records.key[..., :64])),
        (7, records._replace(key=records.key.to(torch.bfloat16))),
        (7, records._replace(delta=records.delta.to(torch.bfloat16))),
        (7, records._replace(key=records.key.flatten(-2))),
        (7, _history(1, 1, 2, 0, 16)),
        (7, _history(1, 1, 2, 16, 0)),
        (8, paths.float()),
        (8, paths.new_empty(1, 2, 2)),
        (9, active.int()),
        (10, out.transpose(1, 2)),
    ):
        with pytest.raises(ValueError, match="OneLA"):
            onela_gdn_decode(*args[:i], bad, *args[i + 1 :])


@pytest.mark.parametrize("hk,hv", [(3, 4), (8, 4)])  # type: ignore[misc]
def test_reject_invalid_groups(hk: int, hv: int) -> None:
    records = _history(1, 1, 2, hk, hv)
    mixed = _rand(2, (2 * hk + hv) * 128)
    state = torch.zeros(1, hv, 128, 128, device="cuda")
    with pytest.raises(ValueError, match="OneLA"):
        onela_gdn_decode(
            state,
            mixed,
            mixed,
            _rand(2, hv),
            _rand(2, hv),
            _rand(hv).float(),
            _rand(hv),
            records,
            torch.empty(1, 2, 0, device="cuda", dtype=torch.int32),
            torch.ones(1, 2, device="cuda", dtype=torch.bool),
            mixed.new_empty(2, hv, 128),
        )
