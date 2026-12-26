# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check OneLA convolution against native vLLM with private Beam windows."""

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.constraints.backend import ConstraintOutput
from vllm_gr.ops.cuda.onela_conv import onela_conv1d
from vllm_gr.v1.beam.attention_pool import BeamAttentionPool
from vllm_gr.v1.beam.dynamic_width import DynamicBeamState

pytestmark = [
    pytest.mark.l2,
    pytest.mark.gpu_test,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def _rand(*shape: int) -> torch.Tensor:
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def _native(
    raw: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, window: torch.Tensor
) -> torch.Tensor:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    rows, channels = raw.shape
    # vLLM reserves slot zero and updates the other slots in place.
    scratch = raw.new_empty((rows + 1, 3, channels))
    scratch[1:].copy_(window.reshape(rows, 3, channels))
    return causal_conv1d_update(
        raw.clone(),
        scratch.transpose(1, 2),
        weight,
        bias,
        "silu",
        conv_state_indices=torch.arange(1, rows + 1, device="cuda", dtype=torch.int32),
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    ("steps", "width", "capacity"),
    [
        (0, 5, 5),
        (1, 6, 6),
        (1, 512, 512),
        (2, 4, 8),
        (3, 8, 4),
        (4, 11, 11),
        (5, 1, 1),
        (6, 20, 32),
    ],
)
def test_native_window(steps: int, width: int, capacity: int) -> None:
    torch.manual_seed(73)
    batch, channels = 2, 6144
    tail = _rand(batch, channels, 3) if steps % 2 else _rand(batch, 3, channels).transpose(1, 2)
    raw = _rand(batch * width, channels + 2048)[:, :channels]
    weight = _rand(channels, 4)
    bias = _rand(channels) if steps % 2 else None
    log = _rand(steps, batch, capacity, channels)
    index_dtype = torch.int64 if width == 1 else torch.int32
    path = torch.randint(capacity, (batch, width, steps + 2), device="cuda", dtype=index_dtype)
    path = path[:, :, 1 : steps + 1]
    path[:, :2] = capacity - 1  # Siblings read the same record, even after a shrink.
    active = torch.ones(batch, width + 1, device="cuda", dtype=torch.bool)[:, :width]
    active[1, 2::3] = False
    path[~active] = -1
    raw[~active.flatten()] = torch.nan

    # Roll all previous frames into a private window, oldest first.
    window = tail.transpose(1, 2)[:, None].expand(batch, width, 3, channels)
    requests = torch.arange(batch, device="cuda")[:, None]
    for step in range(steps):
        frame = log[step, requests, path[:, :, step].clamp_min(0)]
        window = torch.cat((window[:, :, 1:], frame.unsqueeze(2)), dim=2)
    expected = _native(raw, weight, bias, window)
    expected[~active.flatten()] = 0
    inputs = (raw, tail, log, path, active)
    before = tuple(t.clone() for t in inputs)
    actual = onela_conv1d(raw, weight, bias, tail, log, path, active)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(inputs, before, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize(("width", "next_width"), [(4, 2), (2, 4)])  # type: ignore[misc]
def test_dynamic_beam_paths(width: int, next_width: int) -> None:
    """Use the merged Beam selector and independently reorder private windows."""
    torch.manual_seed(19)
    batch, channels, capacity = 2, 320, 4
    pool = BeamAttentionPool(batch, capacity, 1, 3, 16, torch.device("cuda"), torch.bfloat16)
    context = SimpleNamespace(max_batch=batch, max_beams=capacity, max_decode_steps=3, pools=[pool])
    state = DynamicBeamState(context, batch, 3)

    def candidates(rows: int, k: int) -> ConstraintOutput:
        scores = torch.randn(rows, k, device="cuda").log_softmax(1)
        return ConstraintOutput(
            torch.arange(rows * k, dtype=torch.int32, device="cuda").view(rows, k),
            scores,
            torch.ones_like(scores, dtype=torch.bool),
        )

    state.initialize(candidates(batch, width), width)
    tail = _rand(batch, 3, channels)
    weight = _rand(channels, 4)
    log = tail.new_full((2, batch, capacity, channels), torch.nan)
    windows = tail[:, None].expand(batch, width, 3, channels)
    raw = _rand(batch * width, channels)

    # Exercise two consecutive selections at the operator boundary. Following
    # just the latest direct parents would lose the first step after fan-out.
    for step, keep in enumerate((next_width, width), start=1):
        current = state.current_width
        log[step - 1, :, :current].copy_(raw.view(batch, current, channels))
        selected = state.select(candidates(batch * current, 2), current, keep, step)
        windows = torch.cat((windows[:, :, 1:], raw.view(batch, current, 1, channels)), dim=2)
        windows = windows.flatten(0, 1)[selected["out_token_index"]]
        assert state.parent_history is not None and state.scores is not None
        path = state.parent_history[:, :, 1 : state.num_generated_tokens]
        raw = _rand(batch * keep, channels)
        actual = onela_conv1d(
            raw, weight, None, tail.transpose(1, 2), log[:step], path, torch.isfinite(state.scores)
        )
        torch.testing.assert_close(actual, _native(raw, weight, None, windows), rtol=0, atol=0)


def test_invalid_ancestors_do_not_cross_requests() -> None:
    raw, weight, tail, log = _rand(2, 256), _rand(256, 4), _rand(2, 256, 3), _rand(1, 2, 2, 256)
    path = torch.tensor([[[2]], [[-1]]], device="cuda", dtype=torch.int32)
    active = torch.ones((2, 1), device="cuda", dtype=torch.bool)
    result = onela_conv1d(raw, weight, None, tail, log, path, active)
    assert result.isnan().all()
    active.zero_()
    assert not onela_conv1d(raw, weight, None, tail, log, path, active).any()


def test_reject_malformed_inputs() -> None:
    raw, weight, tail, log = _rand(2, 256), _rand(256, 4), _rand(1, 256, 3), _rand(1, 1, 2, 256)
    path = torch.zeros((1, 2, 1), device="cuda", dtype=torch.int32)
    active = torch.ones((1, 2), device="cuda", dtype=torch.bool)
    with pytest.raises(ValueError, match="shape"):
        onela_conv1d(raw, weight, None, tail, log[:0], path, active)
    with pytest.raises(ValueError, match="shape"):
        onela_conv1d(raw, weight[:, :3], None, tail, log, path, active)
    with pytest.raises(ValueError, match="shape"):
        onela_conv1d(raw, weight, _rand(255), tail, log, path, active)
    with pytest.raises(ValueError, match="dtype"):
        onela_conv1d(raw, weight.float(), None, tail, log, path, active)
    with pytest.raises(ValueError, match="dtype"):
        onela_conv1d(raw, weight, None, tail, log, path.float(), active)
    with pytest.raises(ValueError, match="device"):
        onela_conv1d(raw, weight, None, tail, log, path, active.cpu())
    with pytest.raises(ValueError, match="stride"):
        onela_conv1d(_rand(256, 2).T, weight, None, tail, log, path, active)
    with pytest.raises(ValueError, match="stride"):
        onela_conv1d(raw, weight, None, tail, _rand(1, 1, 2, 512)[..., ::2], path, active)
