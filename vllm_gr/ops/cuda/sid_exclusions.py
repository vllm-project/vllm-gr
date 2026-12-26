# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Per-request ``excluded_sids`` at SID step 2: one table and two Triton kernels.

:class:`SidExclusionTable` groups each prompt's banned last tokens ``c`` by
``(prompt, a, b)`` in a CSR index keyed by :func:`sid_key` (fixed
``SID_TOKEN_BITS`` fields, never the vocabulary size). The select op is not
changed: :func:`mask_sid_exclusions_` writes ``-inf`` at each row's banned
children before it and hands the rescore three numbers per row
(:class:`Step2Mask`): the log-sum-exp of the hidden logits and the row's slice
of the table. :func:`rescore_sid_exclusions_` then clears banned picks by token
id and moves the kept scores from the masked window back to the full window,
so they equal the model's unmasked, temperature-scaled log-probabilities. When
banned picks took a dead row's tied slots, it puts back a legal child the op
left out (:class:`Step2Catalog`), so the merge still reports the dead row. The
caller owns the per-row buffers. Only the table grows with a request: it keeps
16 bytes per SID, and its build peaks near 40 bytes per SID on the device plus
24 bytes per SID of pinned staging. Request values never specialize a kernel,
and neither launcher synchronizes with the host.
"""

from __future__ import annotations

import inspect
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from vllm_gr.constraints.scoring import INVALID_LOGIT
from vllm_gr.ops.cuda.rec_constrained_topk import _accumulate_window_lse

# Triton JIT functions intentionally use its untyped DSL values.
# mypy: disable-error-code="misc,no-untyped-def"

# Bits per token field of sid_key; CUDA admission refuses a vocabulary above 2**21 - 1.
SID_TOKEN_BITS = 21

_BLOCK = 128
_LOGITS_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _jit(fn):
    # No argument specializes on its value or its alignment, and both kernels loop over fixed
    # blocks, so only the logits dtype and the mask's POISON compile: see prewarm_sid_exclusions.
    params = inspect.signature(fn).parameters.values()
    return triton.jit(
        fn, do_not_specialize=[p.name for p in params if "constexpr" not in str(p.annotation)]
    )


def sid_key(prompt, a, b):
    """Group key of ``(prompt, a, b)``; works on ints and integer arrays."""
    return (prompt << 2 * SID_TOKEN_BITS) | (a << SID_TOKEN_BITS) | b


@dataclass(frozen=True, slots=True)
class SidExclusionTable:
    """Banned last tokens grouped by ``(prompt, a, b)``, on the device."""

    group_keys: torch.Tensor  # int64 [G], ascending sid_key(prompt, a, b)
    group_offsets: torch.Tensor  # int32 [G + 1]
    banned_c: torch.Tensor  # int32 [N], ascending within each group
    max_group: int  # largest group; bounds the rescore's search

    @classmethod
    def build(
        cls, excluded_sids: Sequence[np.ndarray | None], *, device: torch.device
    ) -> SidExclusionTable | None:
        """Group each prompt's canonical ``[n, 3]`` SIDs; ``None`` when none are sent.

        CUDA admission passes only canonical lists (rows strictly ascending, tokens inside
        ``SID_TOKEN_BITS``), so prompts in order give ascending keys. One copy.
        """
        lists = [
            (prompt, np.asarray(sids, dtype=np.int64))
            for prompt, sids in enumerate(excluded_sids)
            if sids is not None and len(sids)
        ]
        if not lists:
            return None
        sids = np.concatenate([rows for _, rows in lists])
        groups = np.concatenate([sid_key(p, rows[:, 0], rows[:, 1]) for p, rows in lists])
        # Admission guarantees both; a token outside its field would alias another group.
        if sids.min() < 0 or sids.max() >> SID_TOKEN_BITS or (np.diff(groups) < 0).any():
            raise ValueError(
                f"excluded_sids must be canonical rows of tokens in [0, 2**{SID_TOKEN_BITS})"
            )
        starts = np.flatnonzero(np.diff(groups, prepend=-1))
        offsets = np.append(starts, groups.size)
        count = starts.size
        host = torch.empty(
            2 * count + 1 + groups.size,
            dtype=torch.int64,
            pin_memory=torch.device(device).type == "cuda",
        )
        host.numpy()[:] = np.concatenate([groups[starts], offsets, sids[:, 2]])
        packed = host.to(device, non_blocking=True)
        return cls(
            # Its own storage: a view would keep the whole int64 staging copy alive.
            group_keys=packed[:count].clone(),
            group_offsets=packed[count : 2 * count + 1].to(torch.int32),
            banned_c=packed[2 * count + 1 :].to(torch.int32),
            max_group=int(np.diff(offsets).max()),
        )


class Step2Mask(NamedTuple):
    """What the mask found per row; caller-owned, at least ``rows`` long."""

    mass: torch.Tensor  # float32: logsumexp of the hidden logits / T; -inf if none; NaN if poisoned
    start: torch.Tensor  # int32: the row's slice start in table.banned_c
    length: torch.Tensor  # int32: the slice length; 0 when the row has no group


class Step2Catalog(NamedTuple):
    """The select op's step-2 children, read only when a row needs a left-out child back."""

    pair_keys: torch.Tensor  # int64 [P]: ascending (root * vocab_size + a) * vocab_size + b
    child_offsets: torch.Tensor  # int32 [P + 1]
    children: torch.Tensor  # int32: each pair's children, in the op's tie order
    vocab_size: int  # the table's vocabulary size
    trie_ids: torch.Tensor | None  # int32 [rows]: each row's root; None with one root


def no_step2_catalog(device: torch.device) -> Step2Catalog:
    """A catalog with no children, for a select op that never keeps a ``-inf`` pick (the
    unconstrained op): its valid count never exceeds Top-K, so no row needs a child back."""
    return Step2Catalog(
        torch.zeros(1, dtype=torch.int64, device=device),
        torch.zeros(2, dtype=torch.int32, device=device),
        torch.zeros(1, dtype=torch.int32, device=device),
        1,
        None,
    )


def empty_step2_mask(rows: int, *, device: torch.device) -> Step2Mask:
    """Allocate the mask's output once for up to ``rows`` rows."""
    return Step2Mask(
        torch.empty(rows, dtype=torch.float32, device=device),
        torch.empty(rows, dtype=torch.int32, device=device),
        torch.empty(rows, dtype=torch.int32, device=device),
    )


@triton.jit
def _divisor(temperatures_ptr, temperature_count, row):
    # The select ops' rule, which they inline: none means 1.0, one is shared, 0 divides by 1.
    temperature = tl.load(
        temperatures_ptr + tl.where(temperature_count == 1, 0, row),
        mask=temperature_count > 0,
        other=1.0,
    )
    return tl.where(temperature == 0.0, 1.0, temperature)


@_jit
def _mask_sid_exclusions_kernel(
    logits_ptr,
    logits_stride,
    cols,
    vocab_offset,
    prefixes_ptr,
    prefixes_stride,
    row_prompts_ptr,
    temperatures_ptr,
    temperature_count,
    group_keys_ptr,
    group_offsets_ptr,
    banned_c_ptr,
    group_count,
    search_steps,
    mass_ptr,
    start_ptr,
    length_ptr,
    TOKEN_BITS: tl.constexpr,
    POISON: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    a = tl.load(prefixes_ptr + row * prefixes_stride).to(tl.int64)
    b = tl.load(prefixes_ptr + row * prefixes_stride + 1).to(tl.int64)
    prompt = tl.load(row_prompts_ptr + row).to(tl.int64)
    limit = 1 << TOKEN_BITS
    in_range = (a >= 0) & (a < limit) & (b >= 0) & (b < limit)
    # Keys are non-negative, so -1 finds no group; same layout as sid_key.
    query = tl.where(in_range, (prompt << 2 * TOKEN_BITS) | (a << TOKEN_BITS) | b, -1)

    # Lower bound over the sorted group keys.
    lo = tl.zeros((), dtype=tl.int64)
    hi = lo + group_count
    for _ in range(search_steps):
        mid = (lo + hi) // 2
        inside = mid < hi
        right = inside & (tl.load(group_keys_ptr + mid, mask=inside, other=0) < query)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    found = lo < group_count
    found &= tl.load(group_keys_ptr + lo, mask=found, other=-1) == query
    start = tl.where(found, tl.load(group_offsets_ptr + lo), 0)
    length = tl.where(found, tl.load(group_offsets_ptr + lo + 1, mask=found, other=0) - start, 0)

    # Streaming logsumexp of the scaled banned logits inside the window, as the op's normalizer.
    divisor = _divisor(temperatures_ptr, temperature_count, row)
    row_logits = logits_ptr + row * logits_stride
    maximum = tl.full((), float("-inf"), tl.float32)
    total = tl.zeros((), dtype=tl.float32)
    poisoned = tl.zeros((), dtype=tl.int32)
    for first in range(0, length, BLOCK):
        slot = first + tl.arange(0, BLOCK)
        token = tl.load(banned_c_ptr + start + slot, mask=slot < length, other=0)
        local = token.to(tl.int64) - vocab_offset
        inside = (slot < length) & (local >= 0) & (local < cols)
        value = tl.load(row_logits + local, mask=inside, other=float("-inf")).to(tl.float32)
        value = value / divisor
        finite = tl.abs(value) < float("inf")
        if POISON:
            # The table op's normalizer turns NaN or +inf into a NaN row; keep that signal.
            poisoned |= tl.max((~finite & (value != float("-inf"))).to(tl.int32))
        # Only finite values and -inf reach the sum, so its reference stays finite.
        maximum, total = _accumulate_window_lse(
            tl.where(finite, value, float("-inf")), inside, maximum, total
        )
        # Children of one group are unique, so no two slots write one cell.
        hidden = tl.full((BLOCK,), float("-inf"), tl.float32).to(logits_ptr.dtype.element_ty)
        tl.store(row_logits + local, hidden, mask=inside)
    mass = tl.where(total > 0, maximum + tl.log(total), float("-inf"))
    tl.store(mass_ptr + row, tl.where(poisoned != 0, float("nan"), mass))
    tl.store(start_ptr + row, start)
    tl.store(length_ptr + row, length)


@_jit
def _rescore_sid_exclusions_kernel(
    logits_ptr,
    logits_stride,
    cols,
    vocab_offset,
    banned_c_ptr,
    search_steps,
    mass_ptr,
    start_ptr,
    length_ptr,
    token_ids_ptr,
    logprobs_ptr,
    valid_ptr,
    counts_ptr,
    temperatures_ptr,
    temperature_count,
    top_k,
    prefixes_ptr,
    prefixes_stride,
    trie_ids_ptr,
    has_tries,
    table_vocab,
    pair_keys_ptr,
    pair_count,
    pair_steps,
    child_offsets_ptr,
    children_ptr,
    INVALID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(length_ptr + row)
    # A row without a group keeps every output of the select op bit for bit.
    if length > 0:
        start = tl.load(start_ptr + row).to(tl.int64)
        # Pass 1 reads the row: its first valid pick with a finite score, and whether the op
        # picked outside the window, which means it read other logits than the mask.
        first = top_k
        stray = tl.zeros((), dtype=tl.int32)
        for chunk in range(0, top_k, BLOCK):
            k = chunk + tl.arange(0, BLOCK)
            in_k = k < top_k
            picks = row * top_k + k
            local = tl.load(token_ids_ptr + picks, mask=in_k, other=0).to(tl.int64) - vocab_offset
            logprob = tl.load(logprobs_ptr + picks, mask=in_k, other=float("-inf"))
            was_valid = tl.load(valid_ptr + picks, mask=in_k, other=0) != 0
            stray |= tl.max((was_valid & ((local < 0) | (local >= cols))).to(tl.int32))
            finite = was_valid & (tl.abs(logprob) < float("inf"))
            first = tl.minimum(first, tl.min(tl.where(finite, k, top_k)))

        # lse_masked, the op's window logsumexp, from that pick. A banned pick scores -inf
        # after the mask, so this pick is kept and its logit is the model's.
        divisor = _divisor(temperatures_ptr, temperature_count, row)
        at = row * top_k + tl.minimum(first, top_k - 1)
        first_local = tl.load(token_ids_ptr + at).to(tl.int64) - vocab_offset
        readable = (first < top_k) & (first_local >= 0) & (first_local < cols)
        first_logit = tl.load(
            logits_ptr + row * logits_stride + first_local, mask=readable, other=0.0
        ).to(tl.float32)
        lse_masked = first_logit / divisor - tl.load(logprobs_ptr + at)

        # Full window: lp - softplus(mass - lse_masked), torch's (threshold 20). Poison (a NaN
        # mass) or a stray pick makes every kept score NaN, never a silently wrong one. Without
        # mass or a finite reference (the op's own non-finite row), the score stays as it is.
        mass = tl.load(mass_ptr + row)
        gap = mass - lse_masked
        softplus = tl.where(gap > 20.0, gap, tl.log(1.0 + tl.exp(tl.minimum(gap, 20.0))))
        usable = readable & (tl.abs(mass) < float("inf")) & (tl.abs(lse_masked) < float("inf"))
        poisoned = (mass != mass) | (stray != 0)
        shift = tl.where(poisoned, float("nan"), tl.where(usable, softplus, 0.0))

        # Pass 2 clears banned picks by token id, never by score, so a legal -inf pick stays
        # valid and still reaches the merge's dead-row error, and rescores the kept ones.
        cleared_count = tl.zeros((), dtype=tl.int32)
        first_cleared = top_k
        kept_dead = tl.zeros((), dtype=tl.int32)
        for chunk in range(0, top_k, BLOCK):
            k = chunk + tl.arange(0, BLOCK)
            in_k = k < top_k
            picks = row * top_k + k
            token = tl.load(token_ids_ptr + picks, mask=in_k, other=0)
            logprob = tl.load(logprobs_ptr + picks, mask=in_k, other=0.0)
            was_valid = tl.load(valid_ptr + picks, mask=in_k, other=0) != 0
            # Lower bound of each token in the row's ascending children.
            lo = tl.zeros((BLOCK,), dtype=tl.int32)
            hi = lo + length
            for _ in range(search_steps):
                mid = (lo + hi) // 2
                inside = in_k & (mid < hi)
                right = inside & (tl.load(banned_c_ptr + start + mid, mask=inside, other=0) < token)
                lo = tl.where(right, mid + 1, lo)
                hi = tl.where(right, hi, mid)
            hit = in_k & (lo < length)
            banned = hit & (tl.load(banned_c_ptr + start + lo, mask=hit, other=0) == token)
            valid = was_valid & ~banned
            cleared = was_valid & banned
            updated = tl.where(valid, logprob - shift, tl.where(cleared, INVALID, logprob))
            tl.store(logprobs_ptr + picks, updated, mask=in_k)
            tl.store(valid_ptr + picks, valid, mask=in_k)
            cleared_count += tl.sum(cleared.to(tl.int32))
            first_cleared = tl.minimum(first_cleared, tl.min(tl.where(cleared, k, top_k)))
            kept_dead |= tl.max((valid & ~(tl.abs(updated) < float("inf"))).to(tl.int32))

        # Pass 3: a banned pick scores -inf, so the op gave it a slot only after every legal
        # child scoring above -inf: each legal child it left out scores -inf (a NaN logit
        # sorts as one). Without the list the op would have returned the first of them in
        # table order, its tie order, and the merge would report the dead row. Unless a
        # kept pick already does, put that child back into the first cleared slot.
        count = tl.load(counts_ptr + row)
        restored = tl.zeros((), dtype=tl.int32)
        if (cleared_count > 0) & (kept_dead == 0) & (count > top_k):
            a = tl.load(prefixes_ptr + row * prefixes_stride).to(tl.int64)
            b = tl.load(prefixes_ptr + row * prefixes_stride + 1).to(tl.int64)
            root = tl.load(trie_ids_ptr + row, mask=has_tries != 0, other=0).to(tl.int64)
            known = (a >= 0) & (a < table_vocab) & (b >= 0) & (b < table_vocab)
            # The select op's step-2 pair key; keys are non-negative, so -1 finds none.
            query = tl.where(known, (root * table_vocab + a) * table_vocab + b, -1)
            lo = tl.zeros((), dtype=tl.int64)
            hi = lo + pair_count
            for _ in range(pair_steps):
                mid = (lo + hi) // 2
                inside = mid < hi
                right = inside & (tl.load(pair_keys_ptr + mid, mask=inside, other=0) < query)
                lo = tl.where(right, mid + 1, lo)
                hi = tl.where(right, hi, mid)
            found = lo < pair_count
            found &= tl.load(pair_keys_ptr + lo, mask=found, other=-1) == query
            begin = tl.load(child_offsets_ptr + lo, mask=found, other=0).to(tl.int64)
            end = tl.load(child_offsets_ptr + lo + 1, mask=found, other=0).to(tl.int64)
            put_back = end
            for first_child in range(begin, end, BLOCK):
                position = first_child + tl.arange(0, BLOCK)
                child = tl.load(children_ptr + position, mask=position < end, other=0)
                local = child.to(tl.int64) - vocab_offset
                # The op skips children outside the window, so this does too.
                in_window = (position < end) & (local >= 0) & (local < cols)
                lo_c = tl.zeros((BLOCK,), dtype=tl.int32)
                hi_c = lo_c + length
                for _ in range(search_steps):
                    mid_c = (lo_c + hi_c) // 2
                    inside_c = in_window & (mid_c < hi_c)
                    right_c = inside_c & (
                        tl.load(banned_c_ptr + start + mid_c, mask=inside_c, other=0) < child
                    )
                    lo_c = tl.where(right_c, mid_c + 1, lo_c)
                    hi_c = tl.where(right_c, hi_c, mid_c)
                hit_c = in_window & (lo_c < length)
                banned_child = hit_c & (
                    tl.load(banned_c_ptr + start + lo_c, mask=hit_c, other=0) == child
                )
                # Legal children are unmasked; a positive temperature keeps -inf and NaN.
                value = tl.load(
                    logits_ptr + row * logits_stride + local, mask=in_window, other=0.0
                ).to(tl.float32)
                dead = in_window & ~banned_child & ~(value > float("-inf"))
                put_back = tl.minimum(put_back, tl.min(tl.where(dead, position, end)))
            if put_back < end:
                at = row * top_k + first_cleared
                tl.store(token_ids_ptr + at, tl.load(children_ptr + put_back))
                # -inf, as the op scores it, rescored as the kept picks are.
                tl.store(logprobs_ptr + at, float("-inf") - shift)
                tl.store(valid_ptr + at, tl.full((), 1, tl.int1))
                restored += 1
        # Keeps the op's (valid, counts) outputs consistent for any reader of the counts.
        tl.store(counts_ptr + row, count - cleared_count + restored)


def _search_steps(size: int) -> int:
    return max(size, 1).bit_length() + 1


def _check(name: str, tensor: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    """Refuse ``tensor`` unless it is a contiguous ``dtype`` tensor of exactly ``shape``."""
    if tensor.dtype != dtype or tuple(tensor.shape) != shape or not tensor.is_contiguous():
        raise ValueError(
            f"SID exclusions: {name} must be a contiguous {dtype} tensor of shape {shape}, "
            f"got {tensor.dtype} {tuple(tensor.shape)}"
            + ("" if tensor.is_contiguous() else " (not contiguous)")
        )


def _check_common(
    table: SidExclusionTable,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    step2: Step2Mask,
    *others: torch.Tensor,
) -> tuple[int, int]:
    """Check what both launchers read; return ``(rows, cols)`` of the logits window."""
    if (
        logits.ndim != 2
        or logits.dtype not in _LOGITS_DTYPES
        or logits.shape[1] == 0
        or logits.stride(1) != 1
        or logits.stride(0) < logits.shape[1]
    ):
        raise ValueError(
            "SID exclusions: logits must be a float32, bfloat16 or float16 [rows, cols] window "
            f"with cols > 0 and unit-stride rows, got {logits.dtype} {tuple(logits.shape)} "
            f"strides {logits.stride()}"
        )
    rows, cols = logits.shape
    count = temperatures.numel()
    if count not in (0, 1, rows):
        raise ValueError(
            f"SID exclusions: temperatures must hold 0, 1 or {rows} values, got {count}"
        )
    _check("temperatures", temperatures, torch.float32, (count,))
    for name, buffer, dtype in zip(step2._fields, step2, (torch.float32, torch.int32, torch.int32)):
        _check(f"step2.{name}", buffer, dtype, (max(buffer.numel(), rows),))
    tensors = (table.group_keys, table.group_offsets, table.banned_c, temperatures, *step2, *others)
    if any(tensor.device != logits.device for tensor in tensors):
        raise ValueError(
            f"SID exclusions: every tensor must be on the logits device {logits.device}"
        )
    return rows, cols


def mask_sid_exclusions_(
    table: SidExclusionTable,
    logits: torch.Tensor,
    prefixes: torch.Tensor,
    row_prompts: torch.Tensor,
    temperatures: torch.Tensor,
    *,
    vocab_offset: int,
    poison_non_finite: bool,
    out: Step2Mask,
) -> None:
    """Write ``-inf`` at each row's banned children in ``logits``, in place, and fill ``out``.

    ``logits`` is the ``[rows, cols]`` window the select op will read, column 0 being
    global token ``vocab_offset``; ``prefixes`` is int32 ``[rows, >= 2]`` (columns 0 and 1
    are ``a, b``), ``row_prompts`` int32 ``[rows]``, ``temperatures`` the op's own (none,
    one, or one per row). ``poison_non_finite`` follows the op: the table op turns a NaN or
    ``+inf`` logit into a NaN row, the unconstrained op drops non-finite logits.
    """
    rows, cols = _check_common(table, logits, temperatures, out, prefixes, row_prompts)
    if prefixes.ndim != 2 or prefixes.shape[1] < 2:
        raise ValueError(f"SID exclusions: prefixes must be [rows, >= 2], got {prefixes.shape}")
    _check("prefixes", prefixes, torch.int32, (rows, prefixes.shape[1]))
    _check("row_prompts", row_prompts, torch.int32, (rows,))
    if rows == 0:
        return
    groups = table.group_keys.numel()
    _mask_sid_exclusions_kernel[(rows,)](
        logits,
        logits.stride(0),
        cols,
        vocab_offset,
        prefixes,
        prefixes.stride(0),
        row_prompts,
        temperatures,
        temperatures.numel(),
        table.group_keys,
        table.group_offsets,
        table.banned_c,
        groups,
        _search_steps(groups),
        *out,
        TOKEN_BITS=SID_TOKEN_BITS,
        POISON=poison_non_finite,
        BLOCK=_BLOCK,
    )


def rescore_sid_exclusions_(
    table: SidExclusionTable,
    step2: Step2Mask,
    logits: torch.Tensor,
    *,
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    valid_mask: torch.Tensor,
    valid_counts: torch.Tensor,
    temperatures: torch.Tensor,
    vocab_offset: int,
    prefixes: torch.Tensor,
    catalog: Step2Catalog,
) -> None:
    """Clear banned picks and restore full-window scores, in place.

    Pass the masked ``logits``, ``vocab_offset``, ``temperatures`` and ``prefixes`` the
    select op read, its catalog and its ``[rows, top_k]`` outputs. Cleared picks read
    ``INVALID_LOGIT``. A row whose banned picks hid its dead legal children gets the first
    of them back in a cleared slot, scored ``-inf``, as the op without the list would
    return it. ``valid_counts`` then holds the op's count minus the picks cleared, plus
    the one put back.
    """
    trie_ids = catalog.trie_ids
    rows, cols = _check_common(
        table,
        logits,
        temperatures,
        step2,
        token_ids,
        logprobs,
        valid_mask,
        valid_counts,
        prefixes,
        catalog.pair_keys,
        catalog.child_offsets,
        catalog.children,
        *(() if trie_ids is None else (trie_ids,)),
    )
    if token_ids.ndim != 2 or token_ids.shape[1] == 0:
        raise ValueError(f"SID exclusions: token_ids must be [rows, top_k], got {token_ids.shape}")
    top_k = token_ids.shape[1]
    _check("token_ids", token_ids, torch.int32, (rows, top_k))
    _check("logprobs", logprobs, torch.float32, (rows, top_k))
    _check("valid_mask", valid_mask, torch.bool, (rows, top_k))
    _check("valid_counts", valid_counts, torch.int32, (rows,))
    if prefixes.ndim != 2 or prefixes.shape[1] < 2:
        raise ValueError(f"SID exclusions: prefixes must be [rows, >= 2], got {prefixes.shape}")
    _check("prefixes", prefixes, torch.int32, (rows, prefixes.shape[1]))
    pairs = catalog.pair_keys.numel()
    _check("catalog.pair_keys", catalog.pair_keys, torch.int64, (pairs,))
    _check("catalog.child_offsets", catalog.child_offsets, torch.int32, (pairs + 1,))
    _check("catalog.children", catalog.children, torch.int32, (catalog.children.numel(),))
    if trie_ids is not None:
        _check("catalog.trie_ids", trie_ids, torch.int32, (rows,))
    if rows == 0:
        return
    _rescore_sid_exclusions_kernel[(rows,)](
        logits,
        logits.stride(0),
        cols,
        vocab_offset,
        table.banned_c,
        _search_steps(table.max_group),
        *step2,
        token_ids,
        logprobs,
        valid_mask,
        valid_counts,
        temperatures,
        temperatures.numel(),
        top_k,
        prefixes,
        prefixes.stride(0),
        # One pointer type either way; with one root the kernel never reads it.
        prefixes if trie_ids is None else trie_ids,
        int(trie_ids is not None),
        catalog.vocab_size,
        catalog.pair_keys,
        pairs,
        _search_steps(pairs),
        catalog.child_offsets,
        catalog.children,
        INVALID=INVALID_LOGIT,
        BLOCK=_BLOCK,
    )


def prewarm_sid_exclusions(
    device: torch.device,
    *,
    logits_dtypes: Collection[torch.dtype],
    poison_values: Collection[bool],
) -> None:
    """Compile every variant a session can launch: the mask per logits dtype and non-finite
    policy, the rescore per logits dtype. No width, Top-K, row count or list adds one."""
    table = SidExclusionTable.build([np.zeros((1, 3), dtype=np.int32)], device=device)
    assert table is not None
    out = empty_step2_mask(1, device=device)
    prefixes = torch.zeros((1, 3), dtype=torch.int32, device=device)
    temperatures = torch.ones(1, dtype=torch.float32, device=device)
    catalog = no_step2_catalog(device)
    for dtype in logits_dtypes:
        logits = torch.zeros((1, 1), dtype=dtype, device=device)
        for poison in poison_values:
            mask_sid_exclusions_(
                table,
                logits,
                prefixes,
                torch.zeros(1, dtype=torch.int32, device=device),
                temperatures,
                vocab_offset=0,
                poison_non_finite=poison,
                out=out,
            )
        rescore_sid_exclusions_(
            table,
            out,
            logits,
            token_ids=torch.zeros((1, 1), dtype=torch.int32, device=device),
            logprobs=torch.zeros((1, 1), dtype=torch.float32, device=device),
            valid_mask=torch.zeros((1, 1), dtype=torch.bool, device=device),
            valid_counts=torch.zeros(1, dtype=torch.int32, device=device),
            temperatures=temperatures,
            vocab_offset=0,
            prefixes=prefixes,
            catalog=catalog,
        )
    torch.accelerator.synchronize(device)
