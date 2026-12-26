# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""OneLA Gated DeltaNet Decode on shared prompt states and Beam ancestry."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from vllm.third_party.flash_linear_attention.ops.op import exp


class OneLAHistory(NamedTuple):
    """Per-layer append-only records indexed by [step, request, input beam]."""

    raw: torch.Tensor  # BF16 input before convolution, [..., 2 * HK * K + HV * V]
    decay: torch.Tensor  # FP32 [..., HV]
    delta: torch.Tensor  # FP32 [..., HV, V]
    key: torch.Tensor  # FP32 [..., HK, K]


@triton.jit
def _onela_gdn_kernel(
    State,
    Mixed,
    Raw,
    A,
    B,
    LogRate,
    Bias,
    Frames,
    Decays,
    Deltas,
    Keys,
    Paths,
    Active,
    Out,
    batch,
    width,
    capacity,
    STEPS: tl.constexpr,
    stride_mixed: tl.constexpr,
    stride_raw,
    stride_a,
    stride_b,
    stride_path_b,
    stride_path_w,
    stride_path_t,
    stride_active,
    WRITE: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    FV: tl.constexpr,
):
    # Only the x dimension grows with the number of rows.
    idx = tl.program_id(0)
    tile = tl.program_id(1)
    hv = tl.program_id(2)
    hk = hv // (HV // HK)
    request = (idx // width).to(tl.int64)
    beam = (idx % width).to(tl.int64)
    row = idx.to(tl.int64)
    col = tl.arange(0, BK)
    value = tile * BV + tl.arange(0, BV)
    if V % BV == 0:
        lane = tl.full((BV,), True, tl.int1)
    else:
        lane = value < V
    dst = Out + (row * HV + hv) * V + value
    if not tl.load(Active + request * stride_active + beam):
        tl.store(dst, 0.0, lane)
        return

    # Neighboring programs process siblings at the same head and value tile.
    # Only BV rows of the prompt matrix are live in a warp. Replaying the
    # rank-one updates here keeps the packed Decode rounding before each dot.
    base = State + (request * HV + hv) * V * K
    state = tl.load(
        base + value[:, None] * K + col[None, :],
        lane[:, None] & (col[None, :] < K),
        other=0.0,
    )
    if Paths is not None:
        path = Paths + request * stride_path_b + beam * stride_path_w
        valid = tl.full((), True, tl.int1)
        # Unroll the short recommendation histories without expanding long loops.
        for t in tl.range(STEPS, loop_unroll_factor=STEPS if STEPS <= 6 else 1, num_stages=1):
            step = tl.cast(t, tl.int64)
            ancestor = tl.load(path + step * stride_path_t)
            valid = valid & (ancestor >= 0) & (ancestor < capacity)
            ancestor = tl.where(valid, ancestor, 0)
            node = (step * batch + request) * capacity + ancestor
            src = node * HV + hv
            decay = tl.load(Decays + src, valid, other=0.0)
            k_old = tl.load(Keys + (node * HK + hk) * K + col, valid & (col < K), other=0.0)
            d_old = tl.load(Deltas + src * V + value, valid & lane, other=0.0)
            state = tl.fma(d_old[:, None], k_old[None, :], state * decay)

        if not valid:
            tl.store(dst, float("nan"), lane)
            return

    q_col = hk * K + col
    k_col = HK * K + q_col
    v_col = 2 * HK * K + hv * V + value
    x = Mixed + row * stride_mixed
    # Normalize each [1, K] row independently. Keeping the reduction
    # separate from the FP32 log stores preserves the packed kernel's
    # reduction layout even when the row stride is not vector aligned.
    mask_k = col[None, :] < K
    q = tl.load(x + q_col[None, :], mask_k, other=0.0).to(tl.float32)
    k = tl.load(x + k_col[None, :], mask_k, other=0.0).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q, 1) + 1e-6)[:, None] * (K**-0.5)
    k = k / tl.sqrt(tl.sum(k * k, 1) + 1e-6)[:, None]
    q = tl.reshape(q, (BK,))
    k = tl.reshape(k, (BK,))
    a = tl.load(A + row * stride_a + hv).to(tl.float32)
    b = tl.load(B + row * stride_b + hv).to(tl.float32)
    z = a + tl.load(Bias + hv).to(tl.float32)
    softplus = tl.where(z <= 20.0, tl.log(1.0 + tl.exp(z)), z)
    alpha = exp(-tl.exp(tl.load(LogRate + hv)) * softplus)
    v = tl.load(x + v_col, lane, other=0.0).to(tl.float32)
    # Project onto k before the current update and q after it. Moving alpha
    # outside the reductions or distributing q over the update changes FP32.
    decayed = state * alpha
    delta = tl.sigmoid(b) * (v - tl.sum(decayed * k[None, :], 1))
    mixed_state = tl.fma(delta[:, None], k[None, :], decayed)
    y = tl.sum(mixed_state * q[None, :], 1)
    tl.store(dst, y.to(tl.bfloat16), lane)

    if WRITE:
        target = (tl.cast(STEPS, tl.int64) * batch + request) * capacity + beam
        slot = target * HV + hv
        tl.store(Deltas + slot * V + value, delta, lane)
        if tile == 0:
            tl.store(Decays + slot, alpha)
            # One value head per group owns the shared key and raw Q/K.
            src_frame = Raw + row * stride_raw
            dst_frame = Frames + target * (2 * HK * K + HV * V)
            frame_v = tl.arange(0, FV)
            v_idx = 2 * HK * K + hv * V + frame_v
            v_mask = frame_v < V
            tl.store(dst_frame + v_idx, tl.load(src_frame + v_idx, v_mask, other=0.0), v_mask)
            if hv % (HV // HK) == 0:
                tl.store(Keys + (target * HK + hk) * K + col, k, col < K)
                tl.store(dst_frame + q_col, tl.load(src_frame + q_col, col < K, other=0.0), col < K)
                tl.store(dst_frame + k_col, tl.load(src_frame + k_col, col < K, other=0.0), col < K)


def onela_gdn_decode(
    state: torch.Tensor,
    mixed: torch.Tensor,
    raw: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    log_rate: torch.Tensor,
    dt_bias: torch.Tensor,
    records: OneLAHistory,
    ancestors: torch.Tensor,
    active: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Run one Qwen3.5 GDN layer for request-major BF16 Decode rows.

    State is a read-only FP32 prompt snapshot [B, HV, V, K]. Each
    group of HV / HK consecutive value heads shares one query/key head.
    Raw and mixed contain the packed Q, K, V rows before and after convolution.
    The FP32 history preserves packed Decode rounding. Each ancestors[b,w,t]
    indexes a written row in each history field at [t, b], excluding the Prefill
    root. With T ancestors, append active input rows to slot T if present.
    Pass exactly T slots to skip appending on the final Decode step.

    Inactive rows return zero. Out-of-capacity ancestors return NaN. Neither
    appends a record. The caller supplies disjoint output and record buffers.
    """
    bf16 = (mixed, raw, a, b, records.raw, out)
    fp32 = (state, log_rate, records.decay, records.delta, records.key)
    device = state.device
    if not state.is_cuda or any(
        x.device != device for x in (*bf16, *fp32, dt_bias, ancestors, active)
    ):
        raise ValueError("OneLA inputs must share a CUDA device")
    if (
        any(x.dtype != torch.bfloat16 for x in bf16)
        or any(x.dtype != torch.float32 for x in fp32)
        or dt_bias.dtype not in (torch.bfloat16, torch.float32)
        or ancestors.dtype not in (torch.int32, torch.int64)
        or active.dtype != torch.bool
    ):
        raise ValueError("Invalid OneLA GDN dtype")
    if (
        active.ndim != 2
        or ancestors.ndim != 3
        or records.raw.ndim != 4
        or state.ndim != 4
        or records.key.ndim != 5
    ):
        raise ValueError("Invalid OneLA GDN rank")
    batch, width = active.shape
    rows = batch * width
    _, hv, v, k = state.shape
    hk = records.key.size(-2)
    channels = 2 * hk * k + hv * v
    steps = ancestors.size(2)
    slots, _, capacity, _ = records.raw.shape
    history = (slots, batch, capacity)
    if (
        min(batch, width, hk, hv, k, v) < 1
        or hv % hk != 0
        or steps > slots
        or (steps < slots and width > capacity)
        or (steps > 0 and capacity == 0)
        or ancestors.shape[:2] != active.shape
        or state.size(0) != batch
        or mixed.shape != (rows, channels)
        or raw.shape != mixed.shape
        or a.shape != (rows, hv)
        or b.shape != a.shape
        or log_rate.shape != (hv,)
        or dt_bias.shape != log_rate.shape
        or records.raw.shape != (*history, channels)
        or records.decay.shape != (*history, hv)
        or records.delta.shape != (*history, hv, v)
        or records.key.shape != (*history, hk, k)
        or out.shape != (rows, hv, v)
    ):
        raise ValueError("Invalid OneLA GDN shape or history capacity")
    if any(not x.is_contiguous() for x in (state, log_rate, dt_bias, *records, out)) or any(
        x.stride(1) != 1 for x in (mixed, raw, a, b, active)
    ):
        raise ValueError("Invalid OneLA GDN strides")

    # Expose more warps for small batches. Wider batches amortize Q/K
    # normalization and history lookup over twice as many value rows.
    bv = 8 if rows <= 64 else 16
    grid = (rows, triton.cdiv(v, bv), hv)
    with torch.accelerator.device_index(state.get_device()):
        _onela_gdn_kernel[grid](
            state,
            mixed,
            raw,
            a,
            b,
            log_rate,
            dt_bias,
            *records,
            ancestors if steps else None,
            active,
            out,
            batch,
            width,
            capacity,
            steps,
            mixed.stride(0),
            raw.stride(0),
            a.stride(0),
            b.stride(0),
            *ancestors.stride(),
            active.stride(0),
            WRITE=steps < slots,
            HK=hk,
            HV=hv,
            K=k,
            V=v,
            BK=triton.next_power_of_2(k),
            BV=bv,
            FV=triton.next_power_of_2(v),
            num_warps=1,
        )
