# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Independent PyTorch oracle for Gated DeltaNet tests. State has shape [B,H,V,K]."""

import torch
import torch.nn.functional as F


def four_tap(
    x: torch.Tensor, weight: torch.Tensor, past: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # Causal depthwise convolution, kernel size 4. x is a single prompt or B one-token rows.
    batch = past.shape[0]
    data = torch.cat((past, x.view(batch, -1, x.size(-1))), dim=1)
    n = data.shape[1] - 3
    value = data[:, :n].float() * weight[0]
    for i in range(1, 4):
        value.add_(data[:, i : i + n].float() * weight[i])
    return F.silu(value).to(x.dtype).view_as(x), data[:, -3:].contiguous()


def normalize(t: torch.Tensor) -> torch.Tensor:
    x = t.float()
    return (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1.0e-6)).to(t.dtype)


def _expand_heads(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = k.size(1)
    if not heads or q.size(1) != heads or not v.size(1) or v.size(1) % heads:
        raise ValueError("Expected equal Q/K head counts dividing the V head count")
    ratio = v.size(1) // heads
    return q.repeat_interleave(ratio, dim=1), k.repeat_interleave(ratio, dim=1)


def recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # One independent row per beam. No clipping the raw model gates.
    q, k = (x.float() for x in _expand_heads(q, k, v))
    prior = state.float() * g.exp()[..., None, None]
    delta = (v.float() - (prior * k.unsqueeze(-2)).sum(-1)) * beta.float().unsqueeze(-1)
    update = prior + delta.unsqueeze(-1) * k.unsqueeze(-2)
    y = (update * q.unsqueeze(-2)).sum(-1) * (q.shape[-1] ** -0.5)
    return y.to(v.dtype), update


def chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # An independent FP32 time loop. Carry the unrounded state between tokens.
    state = initial.float()
    outputs = []
    for i in range(len(v)):
        row = slice(i, i + 1)
        out, state = recurrent(q[row], k[row], v[row].float(), g[row], beta[row], state)
        outputs.append(out)
    return torch.cat(outputs), state
