# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Replay GDN updates in vLLM packed Decode order without a state matrix per Beam."""

import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.third_party.flash_linear_attention.ops.op import exp

from vllm_gr.ops.cuda.onela import UpdateLog


def _branch_conv(
    conv: torch.Tensor,
    records: UpdateLog,
    history: torch.Tensor,
    raw: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Gather exactly three raw frames, then let native convolution mutate scratch."""
    steps, batch, width = history.shape
    rows, channels = raw.shape
    # Native cache slot zero is reserved. The remaining slots are private
    # to this call, including when two children follow the same parent.
    buf = raw.new_empty((rows + 1, 3, channels))
    frames = buf[1:].view(batch, width, 3, channels)
    for offset in range(3):
        t = steps + offset - 3
        if t < 0:
            frames[:, :, offset].copy_(conv[:, None, :, t])
        else:
            rows_at_t = history[t, :, :, None].expand(batch, width, channels)
            frames[:, :, offset].copy_(records.raw[t].gather(1, rows_at_t))
    slots = torch.arange(1, rows + 1, dtype=torch.int32, device=raw.device)
    return causal_conv1d_update(
        raw.clone(),
        buf.transpose(1, 2),
        weight,
        bias,
        "silu",
        conv_state_indices=slots,
        validate_data=False,
    )


@triton.jit
def _ordered_projection(
    State,
    Mixed,
    A,
    B,
    LogRate,
    Bias,
    Active,
    Parents,
    Decays,
    Deltas,
    Keys,
    Raw,
    RawLog,
    Out,
    width,
    batch,
    capacity,
    steps,
    scale,
    stride_raw,
    PERSIST: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Each program reconstructs only ROWS value rows in registers. Rounding
    # before each dot product is significant, including on the first token.
    block = tl.program_id(0)
    head = tl.program_id(1)
    row = tl.program_id(2)
    request = row // width
    rh = row * H + head
    rows = block * ROWS + tl.arange(0, ROWS)
    if not tl.load(Active + row):
        tl.store(Out + rh * D + rows, 0.0)
        return
    cols = tl.arange(0, D)
    base = (request * H + head) * D * D
    tile = tl.load(State + base + rows[:, None] * D + cols[None, :])

    for t in range(steps):
        # Current paths are compact. Earlier updates retain the original
        # request and step strides even when the number of Beam rows changes.
        parent = tl.load(Parents + t * batch * width + row)
        src = ((t * batch + request) * capacity + parent) * H + head
        decay = tl.load(Decays + src)
        key = tl.load(Keys + src * D + cols)
        delta = tl.load(Deltas + src * D + rows)
        # In the packed step the decayed state feeds the K reduction
        # first. Pin that rounding point even when no old dot is needed.
        tile = tl.fma(delta[:, None], key[None, :], tile * decay)

    x = Mixed + (row * 3 * H + head) * D
    q = tl.load(x + cols).to(tl.float32)
    k = tl.load(x + H * D + cols).to(tl.float32)
    v = tl.load(x + 2 * H * D + rows).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q) + 1e-6)
    k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
    q = q * scale
    z = tl.load(A + rh).to(tl.float32) + tl.load(Bias + head).to(tl.float32)
    rate = tl.load(LogRate + head).to(tl.float32)
    alpha = exp(-tl.exp(rate) * tl.where(z <= 20.0, tl.log(1.0 + tl.exp(z)), z))
    beta = tl.sigmoid(tl.load(B + rh).to(tl.float32))

    # Match the packed kernel's two FP32 reductions and rank-one update.
    tile *= alpha
    update = (v - tl.sum(tile * k[None, :], 1)) * beta
    tile = tl.fma(update[:, None], k[None, :], tile)
    result = tl.sum(tile * q[None, :], 1)
    tl.store(Out + rh * D + rows, result)
    if PERSIST:
        record = (steps * batch + request) * capacity + (row - request * width)
        target = record * H + head
        tl.store(Deltas + target * D + rows, update)
        if block == 0:
            tl.store(Decays + target, alpha)
            tl.store(Keys + target * D + cols, k)
            for part in tl.static_range(3):
                offset = (part * H + head) * D + cols
                frame = tl.load(Raw + row * stride_raw + offset)
                tl.store(RawLog + record * 3 * H * D + offset, frame)


def ordered_replay(
    state: torch.Tensor,
    conv: torch.Tensor,
    records: UpdateLog,
    history: torch.Tensor,
    active: torch.Tensor,
    raw: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    log_rate: torch.Tensor,
    dt_bias: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """Reconstruct a small tile on-chip and append a record only for nonterminal steps."""
    batch, width = active.shape
    rows = batch * width
    heads, dim = 16, 128
    steps = history.size(0)
    capacity = records.raw.size(2)
    if (
        state.shape != (batch, heads, dim, dim)
        or width > capacity
        or records.raw.shape[1:] != (batch, capacity, 3 * heads * dim)
        or steps > records.raw.size(0)
        or raw.shape != (rows, 3 * heads * dim)
        or raw.stride(1) != 1
        or weight.shape != (3 * heads * dim, 4)
        or a.shape != (rows, heads)
        or b.shape != a.shape
        or log_rate.numel() != heads
        or dt_bias.numel() != heads
        or out.shape != (rows, heads, dim)
        or not out.is_contiguous()
    ):
        raise ValueError("Invalid Qwen3.5 OneLA input geometry or history")
    mixed = _branch_conv(conv, records, history, raw, weight, bias)
    # Match vLLM's SM90 FP32 packed Decode reduction tile.
    tile = 4
    _ordered_projection[(dim // tile, heads, rows)](
        state,
        mixed.contiguous(),
        a.contiguous(),
        b.contiguous(),
        log_rate.contiguous(),
        dt_bias.contiguous(),
        active,
        history,
        records.decay,
        records.delta,
        records.key,
        raw,
        records.raw,
        out,
        width,
        batch,
        capacity,
        steps,
        dim**-0.5,
        raw.stride(0),
        PERSIST=steps < records.raw.size(0),
        H=heads,
        D=dim,
        ROWS=tile,
        num_warps=1,
        num_stages=3,
    )
