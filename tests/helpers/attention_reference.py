# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Dense FP32 attention references independent of production attention kernels."""

from collections.abc import Iterable
from itertools import islice

import torch


def dense_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    causal: bool = True,
    soft_cap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 output and natural-log LSE for [..., tokens, heads, dim].

    KV heads are repeated for GQA. Causal rows align at the bottom right,
    including zero output and -inf LSE for rows with no visible keys.
    LSE has shape [..., query_heads, query_tokens].
    """
    group = query.shape[-2] // key.shape[-2]
    assert query.shape[-2] % key.shape[-2] == 0
    q = query.float().transpose(-3, -2)
    k = key.float().repeat_interleave(group, dim=-2).transpose(-3, -2)
    v = value.float().repeat_interleave(group, dim=-2).transpose(-3, -2)
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    if soft_cap:
        scores = soft_cap * torch.tanh(scores / soft_cap)
    if causal:
        q_len, k_len = query.shape[-3], key.shape[-3]
        q_pos = torch.arange(q_len, device=query.device)[:, None]
        k_pos = torch.arange(k_len, device=query.device)[None, :]
        allowed = k_pos <= q_pos + k_len - q_len
        scores = scores.masked_fill(~allowed, -float("inf"))
    lse = torch.logsumexp(scores, dim=-1)
    weights = scores.softmax(dim=-1)
    if causal:
        weights = torch.where(allowed.any(dim=-1, keepdim=True), weights, 0.0)
    output = torch.matmul(weights, v).transpose(-3, -2)
    return output, lse


def gather_paged_kv_reference(
    cache: torch.Tensor, block_table: torch.Tensor, seq_len: int
) -> torch.Tensor:
    """Gather [pages, page_size, heads, dim], ignoring unused table entries."""
    pages = (seq_len + cache.shape[1] - 1) // cache.shape[1]
    indices = block_table[:pages].long()
    return cache.index_select(0, indices).flatten(0, 1)[:seq_len]


def short_suffix_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    pk: torch.Tensor,
    pv: torch.Tensor,
    step: int,
    active: torch.Tensor,
    slot: int = 1,
    *,
    chunk_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FP32 prefix/suffix attention with bounded per-beam KV copies."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    width, _, dim = query.shape
    prefix, lse = dense_attention_reference(query, pk, pv, scale=dim**-0.5, causal=False)

    extent = max(step + 1, 1)
    k = key[slot, :width, :, :extent].transpose(1, 2)
    v = value[slot, :width, :, :extent].transpose(1, 2)
    live = active & (step >= 0)
    k = torch.where(live[:, None, None, None], k, 0)
    v = torch.where(live[:, None, None, None], v, 0)

    # Masked beams retain zero-KV positions in the denominator, including
    # the one-position bootstrap for step=-1; they are not empty sequences.
    dense = torch.empty_like(query, dtype=torch.float32)
    for start in range(0, width, chunk_size):
        end = min(start + chunk_size, width)
        count = end - start
        dense_k = torch.cat((pk[None].expand(count, -1, -1, -1), k[start:end]), dim=1)
        dense_v = torch.cat((pv[None].expand(count, -1, -1, -1), v[start:end]), dim=1)
        output, _ = dense_attention_reference(
            query[start:end, None], dense_k, dense_v, scale=dim**-0.5, causal=False
        )
        dense[start:end] = output[:, 0]
        del dense_k, dense_v, output
    return prefix, lse.contiguous(), dense


def segmented_attention_reference(
    query: torch.Tensor,
    segments: Iterable[tuple[int, int, torch.Tensor, torch.Tensor]],
    *,
    scale: float,
    soft_cap: float | None = None,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Consume dense beam histories lazily and place outputs in query order."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    iterator = iter(segments)
    result = torch.empty_like(query)
    while chunk := list(islice(iterator, chunk_size)):
        q = torch.stack([query[start : start + count] for start, count, _, _ in chunk])
        k = torch.stack([segment[2] for segment in chunk])
        v = torch.stack([segment[3] for segment in chunk])
        output, _ = dense_attention_reference(q, k, v, scale=scale, causal=True, soft_cap=soft_cap)
        for index in range(len(chunk)):
            start, count = chunk[index][:2]
            result[start : start + count] = output[index]
        del chunk, q, k, v, output
    return result
