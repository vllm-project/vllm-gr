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


def recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # One independent row per beam. No clipping the raw model gates.
    q, k = [x.float().repeat_interleave(2, dim=1) for x in (q, k)]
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
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Solve the unit triangular system in each block by recursive partitioning.
    # Prefix differences never exponentiate a positive masked value.
    n, h, d = v.shape
    c = chunk_size
    if initial.shape != (1, h, d, d) or not n or c <= 0 or c & (c - 1):
        raise ValueError("Expected one prompt and a power-of-two block size")
    # Zero decay logits and update gates make the padded suffix an identity.
    pad = -n % c
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v))
        g, beta = (F.pad(t, (0, 0, 0, pad)) for t in (g, beta))
    blocks = (n + pad) // c

    def pack(x: torch.Tensor) -> torch.Tensor:
        return (
            x.float()
            .reshape(blocks, c, h, -1)
            .transpose(1, 2)
            .contiguous()
            .view(-1, c, x.shape[-1])
        )

    q, k = [pack(x.repeat_interleave(2, dim=1)) for x in (q, k)]
    q.mul_(d**-0.5)
    v0 = pack(v)
    beta = pack(beta.unsqueeze(-1))
    cum = pack(g.unsqueeze(-1)).cumsum(1)
    decay = (cum - cum.transpose(1, 2)).clamp_max(0.0).exp().tril()
    kt = k.transpose(1, 2).contiguous()
    rel = torch.bmm(q, kt) * decay
    # delta_i = beta_i(v_i - k_i * exp(G_i) S0) + L_ij delta_j
    lower = -(torch.bmm(k, kt) * decay * beta).tril(-1)
    # Invert each 2x2 block-triangular partition from the diagonal outward.
    # Avoid large powers of the strict lower triangle on correlated real keys.
    ids = torch.arange(c, device=q.device)
    inv = (
        torch.eye(c, dtype=q.dtype, device=q.device)[None]
        .expand(lower.size(0), -1, -1)
        .contiguous()
    )
    for i in range(c.bit_length() - 1):
        half = 2**i
        blocks_at_size = ids // (half * 2)
        right = (ids % (half * 2)) >= half
        part = (
            (blocks_at_size[:, None] == blocks_at_size[None, :])
            & right[:, None]
            & (~right[None, :])
        )
        inv = inv + torch.bmm(torch.bmm(inv, lower * part), inv)
    transformed = torch.bmm(inv, torch.cat([v0 * beta, (k * beta) * cum.exp()], dim=-1))
    u, w = transformed.split(d, dim=-1)
    end = cum[:, -1:, :]
    lastk = (k * (end - cum).exp()).transpose(1, 2).contiguous()

    def rows(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(blocks, h, *x.shape[1:]).contiguous()

    u, w, lastk, fade = map(rows, (u, w, lastk, end.exp()))
    s = initial[0].transpose(-1, -2).float().contiguous()
    states: list[torch.Tensor] = []
    for i in range(blocks):
        states.append(s)
        update = u[i] - torch.bmm(w[i], s)
        s = fade[i] * s + torch.bmm(lastk[i], update)
    prev = torch.stack(states).flatten(0, 1)
    delta = u.flatten(0, 1) - torch.bmm(w.flatten(0, 1), prev)
    out = torch.bmm(q * cum.exp(), prev) + torch.bmm(rel, delta)
    out = out.reshape(blocks, h, c, d).transpose(1, 2).reshape(n + pad, h, d)[:n]
    return out.to(v.dtype), s.transpose(1, 2).contiguous().unsqueeze(0)
