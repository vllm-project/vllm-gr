# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-prompt Gated DeltaNet with FP32 state arithmetic on Ascend."""

import torch
import torch.nn.functional as F

_BLOCK = 64
# Bound workspace independently of prompt length. Carry FP32 state across windows.
_WINDOW = 2048


def _inverse(lower: torch.Tensor) -> torch.Tensor:
    """Invert I - L for strictly lower L by merging adjacent diagonal blocks."""
    size = lower.shape[-1]
    group = torch.arange(size, device=lower.device, dtype=torch.int32)
    inv = torch.eye(size, device=lower.device, dtype=lower.dtype).expand_as(lower).contiguous()
    for _ in range(size.bit_length() - 1):
        group = group // 2
        # The only new entries are lower-left blocks C. Their inverse blocks
        # are D^-1 C A^-1, using the two inverses from the previous level.
        part = lower * (group[:, None] == group)
        lower = lower - part
        inv = torch.baddbmm(inv, inv, torch.bmm(part, inv))
    return inv


def _window(q, k, v, g, beta, state):
    n, heads, dim = v.shape
    pad = -n % _BLOCK

    def pack(x):
        if pad:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))
        return x.view(-1, _BLOCK, heads, x.size(-1)).transpose(1, 2).flatten(0, 1).float()

    q, k, v, g, beta = map(pack, (q, k, v, g.unsqueeze(-1), beta.unsqueeze(-1)))
    prefix = g.cumsum(1)
    # Mask before exp so the unused upper triangle cannot overflow.
    decay = (prefix - prefix.transpose(1, 2)).tril().exp().tril()
    kt = k.transpose(1, 2)
    lower = -(torch.bmm(k, kt) * decay * beta).tril(-1)
    exp = prefix.exp()
    # Within each block, the update is U + W @ incoming_state.
    uw = torch.bmm(_inverse(lower), torch.cat((beta * v, -beta * exp * k), dim=-1))
    end = prefix[:, -1:]
    keys = k * (end - prefix).exp()
    # Compose each block into one affine transition and scan in time order.
    advance = torch.bmm(keys.transpose(1, 2), uw).view(-1, heads, dim, 2 * dim)
    bias, transition = advance.split(dim, -1)
    identity = torch.eye(dim, device=k.device, dtype=k.dtype)
    transition = transition + end.exp().view(-1, heads, 1, 1) * identity
    states = [state]
    for b, a in zip(bias.unbind(), transition.unbind()):
        states.append(torch.baddbmm(b, a, states[-1]))
    previous = torch.stack(states[:-1]).flatten(0, 1)
    u, w = uw.split(dim, -1)
    delta = torch.baddbmm(u, w, previous)
    out = torch.bmm(q * exp, previous) + torch.bmm(torch.bmm(q, kt) * decay, delta)
    out = out.view(-1, heads, _BLOCK, dim).transpose(1, 2).reshape(-1, heads, dim)
    return out[:n], states[-1]


def gdn_prefill(q, k, v, g, beta):
    """Run raw model gates, then store output and [1,H,V,K] state in model dtype."""
    # CANN 9.3.0 ChunkGatedDeltaRule requires g >= -1 and 0 < beta < 1.
    # Qwen3.5 violates both on real prompts. Never clip gates or synchronize
    # the device to select a different recurrence based on their values.
    _, heads, dim = v.shape
    state = v.new_zeros((heads, dim, dim), dtype=torch.float32)
    outputs = []
    for start in range(0, len(v), _WINDOW):
        rows = slice(start, start + _WINDOW)
        out, state = _window(q[rows], k[rows], v[rows], g[rows], beta[rows], state)
        outputs.append((out * dim**-0.5).to(v.dtype))
    output = torch.cat(outputs) if len(outputs) > 1 else outputs[0]
    return output, state.transpose(1, 2).contiguous().unsqueeze(0).to(v.dtype)


def gdn_decode(q, k, v, g, beta, prior, parents):
    """Advance private [beam,H,V,K] states, including repeated parents."""
    # BF16 sigmoid can round to 1, outside CANN RecurrentGatedDeltaRule's
    # open interval. Keep the raw gates and round only at the state boundary.
    state = prior.index_select(0, parents).float()
    state.mul_(g.exp()[..., None, None])
    key = k.float().unsqueeze(-2)
    residual = v.float() - (state * key).sum(-1)
    update = residual * beta.float().unsqueeze(-1)
    state.addcmul_(update.unsqueeze(-1), key)
    out = (state * q.float().unsqueeze(-2)).sum(-1) * q.size(-1) ** -0.5
    return out.to(v.dtype), state.to(prior.dtype)
