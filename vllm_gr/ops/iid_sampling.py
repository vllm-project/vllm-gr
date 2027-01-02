# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Sample children of compact SID prefixes without depending on worker state."""

import torch


def sanitize_logits(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return safe rows and a device mask of errors to report to the caller.

    Padding uses negative infinity. An empty row, a NaN or a positive infinity
    cannot define a distribution. Keep one finite placeholder on such rows so
    the caller can report the error asynchronously after the sampling step.
    """
    bad = ~logits.isfinite().any(1) | logits.isnan().any(1) | logits.isposinf().any(1)
    safe = logits.masked_fill(bad[:, None], -torch.inf)
    safe[:, 0] = torch.where(bad, 0.0, safe[:, 0])
    return safe, bad


def draw_children(
    ids: torch.Tensor,
    scores: torch.Tensor,
    counts: torch.Tensor,
    total: int,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator,
    *,
    coalesce: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw with replacement from each parent's legal, sanitized scores.

    The caller supplies total = sum(counts) to avoid reading a device scalar.
    Each parent has a distinct row, even when several users share a prefix.
    Return parent rows, tokens, multiplicities and conditional log probabilities.
    With coalescing disabled, each occurrence keeps its own row and count of one.
    """
    fp32 = torch.finfo(torch.float32)
    if not fp32.tiny <= temperature <= fp32.max:
        raise ValueError("temperature must be a positive, normal FP32 value")
    scores = scores.float()
    if temperature < 1:
        # Scaling a large positive logit can overflow before softmax centers it.
        scores = scores - scores.amax(dim=1, keepdim=True)
    scores = scores / temperature
    scores, order = scores.sort(dim=1, stable=True)
    ids = ids.gather(1, order)
    if 0 < top_k < scores.shape[1]:
        scores.masked_fill_(scores < scores[:, -top_k, None], -torch.inf)
    if top_p < 1:
        discard = scores.softmax(1).cumsum(1) <= 1 - top_p
        discard[:, -1] = False
        scores.masked_fill_(discard, -torch.inf)
    probs = scores.softmax(1)
    cdf = probs.cumsum(1)
    cdf[:, -1] = 1
    parents = torch.repeat_interleave(
        torch.arange(len(counts), device=ids.device), counts, output_size=total
    )
    # A low-precision process default would make some FP32 CDF intervals unreachable.
    uniforms = torch.rand(total, generator=generator, device=ids.device, dtype=torch.float32)
    # Each draw searches its parent's CDF. Construct and normalize each distribution once.
    if cdf.is_cuda:
        from vllm_gr.ops.cuda.iid_sampling import search_parent_cdfs

        columns = search_parent_cdfs(cdf, parents, uniforms)
    else:
        columns = torch.searchsorted(
            cdf.index_select(0, parents), uniforms[:, None], right=True
        ).flatten()
    if coalesce:
        parents, columns, child_counts = _group_draws(parents, columns, ids.shape[1])
    else:
        child_counts = torch.ones_like(parents)
    return parents, ids[parents, columns], child_counts, probs[parents, columns].log()


def _group_draws(
    parents: torch.Tensor, columns: torch.Tensor, degree: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Include the parent in the key so equal tokens from different paths stay distinct."""
    packed, counts = (parents * degree + columns).unique(return_counts=True)
    return packed // degree, packed % degree, counts
