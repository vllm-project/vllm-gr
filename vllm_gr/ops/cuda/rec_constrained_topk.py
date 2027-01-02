# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA constrained Top-K with table lookup and gather fused in Triton."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import triton
import triton.language as tl

from vllm_gr.config.models import MAX_CONSTRAINT_CANDIDATE_WIDTH
from vllm_gr.constraints.scoring import INVALID_LOGIT

# Triton JIT functions intentionally use its untyped DSL values.
# mypy: disable-error-code="misc,no-untyped-def"


# Constraint-table kernels retain their independent output capacity.
MAX_TOP_K = MAX_CONSTRAINT_CANDIDATE_WIDTH
MAX_SORT_BLOCK = 65536
CONSTRAINED_SLICE_ALIGNMENT = 2048
_OCCUPANCY_MIN_ROWS = 65


def _stage_register_limit(rows: int, block: int) -> int | None:
    # A wide root sets register demand for all three device branches. Let
    # small launches keep it in registers. At higher row counts allow three
    # 256-thread blocks per 64K-register SM to overlap the Decode reductions.
    return 80 if block >= 4096 and rows >= _OCCUPANCY_MIN_ROWS else None


def stage_topk_warmup_rows(max_rows: int, block: int) -> tuple[int, ...]:
    """Cover each reachable register limit without allocating a full Decode batch."""
    if _stage_register_limit(max_rows, block) is not None:
        return (1, _OCCUPANCY_MIN_ROWS)
    return (1,)


def validate_cuda_sort_capacity(
    first_token_count: int,
    max_prefix1_degree: int,
    max_prefix2_degree: int,
) -> None:
    """Validate the table-wide sort extents required by the CUDA kernel.

    Unchecked Worker launches rely on this invariant being established once
    when CUDA tables are loaded, rather than repeating structural table
    validation on every sampling step.
    """

    for name, candidate_count in (
        ("first_token_ids", first_token_count),
        ("max_prefix1_degree", max_prefix1_degree),
        ("max_prefix2_degree", max_prefix2_degree),
    ):
        if isinstance(candidate_count, bool) or not isinstance(candidate_count, int):
            raise TypeError(f"{name} candidate count must be an int")
        if candidate_count < 0:
            raise ValueError(f"{name} candidate count must be non-negative")
        block = triton.next_power_of_2(max(candidate_count, 1))
        if block > MAX_SORT_BLOCK:
            raise ValueError(
                f"{name} candidate degree {candidate_count} requires sort block "
                f"{block}, above supported {MAX_SORT_BLOCK}"
            )


@triton.jit
def _lookup_constraint_tokens(
    prefixes,
    trie_ids,
    first_offsets,
    first_ids,
    prefix1_offsets,
    prefix1_values,
    pair_keys,
    prefix2_offsets,
    prefix2_values,
    row,
    prefix_stride,
    table_vocab_size,
    pair_count,
    first_count,
    step,
    TRIE_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
    PAIR_BLOCK: tl.constexpr = 0,
    state_buffers=None,
    state_width=0,
    top_k=0,
):
    offsets = tl.arange(0, BLOCK)
    begin = tl.full((), 0, tl.int64)
    degree = tl.cast(first_count, tl.int64)
    root = tl.full((), 0, tl.int64)
    if TRIE_COUNT > 1:
        # Checked entrypoints or Worker admission already validated root IDs.
        root = tl.load(trie_ids + row).to(tl.int64)
        begin = tl.load(first_offsets + root).to(tl.int64)
        end = tl.load(first_offsets + root + 1).to(tl.int64)
        degree = end - begin
    if step == 1:
        first = tl.load(prefixes + row * prefix_stride).to(tl.int64)
        prefix_valid = (first >= 0) & (first < table_vocab_size)
        safe_first = tl.where(prefix_valid, first, 0)
        if TRIE_COUNT > 1:
            safe_first = tl.where(prefix_valid, root * table_vocab_size + safe_first, 0)
        begin = tl.load(prefix1_offsets + safe_first).to(tl.int64)
        end = tl.load(prefix1_offsets + safe_first + 1).to(tl.int64)
        degree = tl.where(prefix_valid, end - begin, 0)
    elif step == 2:
        if state_buffers is not None and state_width > 0:
            # Grouped flat indices are request-local, even when multiple
            # children survive from the same parent. Only step 1 writes
            # next_states, so this gather cannot race with another CTA.
            next_states, grouped = state_buffers
            flat = tl.load(grouped + row)
            stride = state_width * top_k
            slot = (row // state_width) * stride + flat
            found_pos = tl.load(next_states + slot, mask=(flat >= 0) & (flat < stride), other=-1)
            found = (found_pos >= 0) & (found_pos < pair_count)
        else:
            first = tl.load(prefixes + row * prefix_stride).to(tl.int64)
            second = tl.load(prefixes + row * prefix_stride + 1).to(tl.int64)
            prefix_valid = (
                (first >= 0)
                & (first < table_vocab_size)
                & (second >= 0)
                & (second < table_vocab_size)
            )
            if PAIR_BLOCK > 0 and PAIR_BLOCK <= 1024:
                # The validated CSR row and pair_keys use the same edge order.
                # V2 knows the full row capacity, so all lanes can probe together.
                first_row = root * table_vocab_size + first
                lo = tl.load(prefix1_offsets + first_row, mask=prefix_valid, other=0)
                hi = tl.load(prefix1_offsets + first_row + 1, mask=prefix_valid, other=0)
                pos = lo + tl.arange(0, PAIR_BLOCK)
                values = tl.load(
                    prefix1_values + pos, mask=(pos < hi) & (pos < pair_count), other=-1
                )
                found_pos = tl.min(tl.where(values == second, pos, pair_count), axis=0)
                found = prefix_valid & (found_pos < pair_count)
            else:
                query = first * table_vocab_size + second
                if TRIE_COUNT > 1:
                    query += root * table_vocab_size * table_vocab_size
                low = 0
                high = pair_count
                for _ in tl.static_range(0, 32):
                    active = low < high
                    mid = (low + high) // 2
                    safe_mid = tl.maximum(0, tl.minimum(mid, pair_count - 1))
                    key = tl.load(pair_keys + safe_mid, mask=active & (pair_count > 0), other=0)
                    take_right = active & (key < query)
                    low = tl.where(take_right, mid + 1, low)
                    high = tl.where(active & ~take_right, mid, high)
                found_pos = tl.maximum(0, tl.minimum(low, pair_count - 1))
                found_key = tl.load(
                    pair_keys + found_pos,
                    mask=(pair_count > 0) & (low < pair_count),
                    other=-1,
                )
                found = prefix_valid & (pair_count > 0) & (low < pair_count) & (found_key == query)
        safe_pos = tl.where(found, found_pos, 0)
        begin = tl.load(prefix2_offsets + safe_pos, mask=found, other=0).to(tl.int64)
        end = tl.load(prefix2_offsets + safe_pos + 1, mask=found, other=0).to(tl.int64)
        degree = tl.where(found, end - begin, 0)

    candidate_mask = offsets < degree
    if step == 0:
        # Keep single-Trie addressing independent of device-driven prefix offsets.
        first_begin = begin if TRIE_COUNT > 1 else 0
        token = tl.load(first_ids + first_begin + offsets, mask=candidate_mask, other=0)
    elif step == 1:
        token = tl.load(prefix1_values + begin + offsets, mask=candidate_mask, other=0)
    else:
        token = tl.load(prefix2_values + begin + offsets, mask=candidate_mask, other=0)
    return offsets, begin, degree, token, candidate_mask


@triton.jit
def _accumulate_window_lse(value, valid, maximum, total):
    updated = tl.maximum(maximum, tl.max(value, axis=0))
    # Use a finite reference for an all-minus-infinity prefix. Both the old
    # state and these logits then contribute zero without evaluating inf - inf.
    reference = tl.where(updated == -float("inf"), 0.0, updated)
    old = total * tl.where(maximum == -float("inf"), 0.0, tl.exp(maximum - reference))
    return updated, old + tl.sum(tl.where(valid, tl.exp(value - reference), 0.0), axis=0)


@triton.jit
def _scan_window(row_logits, size, stride, temperature, maximum, total, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    for tile in tl.range(0, tl.cdiv(size, BLOCK)):
        idx = tile * BLOCK + offsets
        valid = idx < size
        values = tl.load(row_logits + idx * stride, mask=valid, other=-float("inf"))
        scaled = values.to(tl.float32) / temperature
        maximum, total = _accumulate_window_lse(scaled, valid, maximum, total)
    return maximum, total


@triton.jit
def _accumulate_window_pair(values, temperature, maximum, total):
    # Each row of the 2-D reduction is one original normalization tile.
    # Reduce both rows together, but apply their running maxima and rescale
    # their sums in order. Combining the tiles into one sum changes rounding.
    matrix = values.to(tl.float32) / temperature
    left, right = tl.split(tl.max(matrix, axis=1))
    first = tl.maximum(maximum, left)
    second = tl.maximum(first, right)
    a = tl.where(first == -float("inf"), 0.0, first)
    b = tl.where(second == -float("inf"), 0.0, second)
    refs = tl.join(a, b)
    sums = tl.sum(tl.exp(matrix - refs[:, None]), axis=1)
    sum_a, sum_b = tl.split(sums)
    total = total * tl.where(maximum == -float("inf"), 0.0, tl.exp(maximum - a)) + sum_a
    total = total * tl.where(first == -float("inf"), 0.0, tl.exp(first - b)) + sum_b
    return second, total


@triton.jit
def _load_window_pair(row_logits, size, stride, tile, BLOCK: tl.constexpr):
    # Each row is one original tile. Flattening 4096 elements before
    # reshaping can pick up the candidate block's layout and change FP32
    # rounding. Masked columns contribute exp(-inf) = 0.
    offsets = tl.arange(0, 2)[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    idx = tile * BLOCK + offsets
    return tl.load(row_logits + idx * stride, mask=idx < size, other=-float("inf"))


@triton.jit
def _window_denominator(row_logits, size, stride, temperature, leading, BLOCK: tl.constexpr):
    maximum = tl.full((), -float("inf"), tl.float32)
    total = tl.zeros((), tl.float32)
    start: tl.constexpr = 2 if leading is None else 4
    if leading is None:
        pair = _load_window_pair(row_logits, size, stride, 0, BLOCK)
    else:
        first, pair = leading
        maximum, total = _accumulate_window_pair(first, temperature, maximum, total)
    for tile in tl.range(start, tl.cdiv(size, BLOCK), 2):
        upcoming = _load_window_pair(row_logits, size, stride, tile, BLOCK)
        maximum, total = _accumulate_window_pair(pair, temperature, maximum, total)
        pair = upcoming
    maximum, total = _accumulate_window_pair(pair, temperature, maximum, total)
    # Preserve NaNs in the denominator to surface beam_device_error.
    return tl.where(maximum != -float("inf"), maximum + tl.log(total), 0.0)


@triton.jit(
    do_not_specialize=[
        "start",
        "cols",
        "vocab_size",
        "vocab_offset",
        "pair_count",
        "first_count",
        "temperature_count",
    ]
)
def _stream_constraint_logits_kernel(
    logits,
    candidate_logits,
    denominator_stats,
    prefixes,
    trie_ids,
    first_offsets,
    first_ids,
    prefix1_offsets,
    prefix1_values,
    pair_keys,
    prefix2_offsets,
    prefix2_values,
    temperatures,
    device_step,
    start,
    cols,
    vocab_size,
    vocab_offset,
    prefix_stride: tl.constexpr,
    candidate_stride: tl.constexpr,
    table_vocab_size: tl.constexpr,
    pair_count,
    first_count,
    temperature_count,
    TRIE_COUNT: tl.constexpr,
    step: tl.constexpr,
    DEVICE_STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    WINDOW_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if DEVICE_STEP:
        step = tl.minimum(tl.maximum(tl.load(device_step), 0), 2)
    offsets, begin, degree, token, candidate_mask = _lookup_constraint_tokens(
        prefixes,
        trie_ids,
        first_offsets,
        first_ids,
        prefix1_offsets,
        prefix1_values,
        pair_keys,
        prefix2_offsets,
        prefix2_values,
        row,
        prefix_stride,
        table_vocab_size,
        pair_count,
        first_count,
        step,
        TRIE_COUNT,
        BLOCK,
    )
    local = token.to(tl.int64) - vocab_offset
    candidate_mask &= (local >= 0) & (local < vocab_size)
    in_block = candidate_mask & (local >= start) & (local < start + cols)
    values = tl.load(logits + row * cols + local - start, mask=in_block, other=0)
    tl.store(candidate_logits + row * candidate_stride + offsets, values, mask=in_block)
    temperature_index = tl.where(temperature_count == 1, 0, row)
    temperature = tl.load(temperatures + temperature_index, mask=temperature_count > 0, other=1.0)
    temperature = tl.where(temperature == 0.0, 1.0, temperature)
    maximum = tl.load(denominator_stats + row * 2, mask=start > 0, other=-float("inf"))
    total = tl.load(denominator_stats + row * 2 + 1, mask=start > 0, other=0.0)
    if tl.sum(candidate_mask.to(tl.int32), axis=0) > 0:
        maximum, total = _scan_window(
            logits + row * cols, cols, 1, temperature, maximum, total, WINDOW_BLOCK
        )
    tl.store(denominator_stats + row * 2, maximum)
    tl.store(denominator_stats + row * 2 + 1, total)


@triton.jit
def _radix_step(part, prefix, rank, K: tl.constexpr):
    # The suffix straddles the requested rank at exactly one bin. Pack its
    # index and number of higher keys into one reduction. At that bin the
    # latter is strictly below rank <= K, so the fields cannot overlap.
    bins = tl.arange(0, 256)
    digit = (part & 255).to(tl.int32)
    hist = tl.histogram(digit, 256, mask=(part >> 8) == prefix)
    suffix = tl.cumsum(hist, 0, reverse=True)
    higher = suffix - hist
    cutoff = (higher < rank) & (suffix >= rank)
    result = tl.max(tl.where(cutoff, bins * K + higher, 0), 0)
    return (prefix << 8) | (result // K).to(tl.uint32), rank - result % K


@triton.jit
def _take_last(ordered, offsets, prefix, SHIFT: tl.constexpr):
    # At most 16 score bits remain. Higher bits within the bin are
    # constant, so one unsigned max resolves both the score and CSR tie.
    part = ordered >> SHIFT
    in_bin = part == prefix
    tail = (ordered << 16) | (65535 - offsets).to(tl.uint32)
    best = tl.max(tl.where(in_bin, tail, 0), 0)
    winner = offsets == 65535 - (best & 65535).to(tl.int32)
    take = (part > prefix) | (in_bin & winner)
    return take, tl.cumsum(take.to(tl.int32), 0) - 1


@triton.jit
def _take_cutoff(ordered, prefix, rank, count, K: tl.constexpr):
    threshold, needed = _radix_step(ordered, prefix, rank, K)
    higher = ordered > threshold
    tied = (ordered == threshold) & (count > 0)
    # Give greater keys the first slots and fill the tail with the first
    # needed ties. One scan counts both. There can be 65536 ties but at
    # most K-1 strictly greater keys, so the two fields cannot overlap.
    counts = tl.cumsum((higher.to(tl.int32) << 17) | tied.to(tl.int32), 0)
    ordinal = counts & ((1 << 17) - 1)
    take = higher | (tied & (ordinal <= needed))
    dst = tl.where(higher, counts >> 17, count - needed + ordinal).to(tl.int32) - 1
    return take, dst


@triton.jit
def _compact_topk(key, offsets, count, valid, ids, keys, BITS: tl.constexpr, K: tl.constexpr):
    # Skip the longer FP32 radix search if every valid candidate fits.
    if BITS == 32 and count == tl.sum(valid, 0):
        take = valid
        dst = tl.cumsum(take.to(tl.int32), 0) - 1
    else:
        # Bias signed scores into unsigned order. Refine the cutoff one byte
        # at a time, considering only keys that matched the preceding digits.
        rank = tl.maximum(count, 1)
        ordered = key.to(tl.uint32) + (1 << (BITS - 1))
        prefix = tl.full((), 0, tl.uint32)
        # Start with the high half of the key. Once the boundary bin
        # needs only one key, the low bits and its offset fit in 32 bits.
        for i in tl.static_range(BITS // 16):
            part = ordered >> (BITS - 8 - 8 * i)
            prefix, rank = _radix_step(part, prefix, rank, K)

        if BITS == 32 and rank == 1:
            take, dst = _take_last(ordered, offsets, prefix, 16)
        else:
            if BITS == 32:
                prefix, rank = _radix_step(ordered >> 8, prefix, rank, K)
            if BITS == 32 and rank == 1:
                take, dst = _take_last(ordered, offsets, prefix, 8)
            else:
                take, dst = _take_cutoff(ordered, prefix, rank, count, K)

    # Reuse this row's output slots until all warps have read the survivors.
    tl.store(ids + dst, offsets, mask=take)
    tl.store(keys + dst, key, mask=take)
    tl.debug_barrier()
    idx = tl.arange(0, K)
    compact_offsets = tl.load(ids + idx, mask=idx < count, other=0)
    compact_key = tl.load(keys + idx, mask=idx < count, other=-1 << (BITS - 1))
    tl.debug_barrier()
    return compact_key, compact_offsets


@triton.jit
def _rank_candidates(
    score,
    valid,
    offsets,
    count,
    ids,
    keys,
    DTYPE: tl.constexpr,
    K: tl.constexpr,
    DEFER_SORT: tl.constexpr = False,
):
    # Descending signed order: score first, then the smaller CSR offset.
    # MAX_SORT_BLOCK bounds offsets by 65535, including the widest row.
    WIDE: tl.constexpr = DTYPE == tl.float32
    BITS: tl.constexpr = 32 if WIDE else 16
    INT: tl.constexpr = tl.int32 if WIDE else tl.int16
    PACKED: tl.constexpr = tl.int64 if WIDE else tl.int32
    bits = score.to(DTYPE).to(INT, bitcast=True).to(tl.int32)
    MAGNITUDE: tl.constexpr = (1 << (BITS - 1)) - 1
    key = tl.where(bits < 0, bits ^ MAGNITUDE, bits)
    # NaNs have already become -inf, so the minimum key is free for padding.
    key = tl.where(valid, key, -1 - MAGNITUDE)
    # On wide rows, sort only the survivors. Top-1 needs just a reduction.
    MIN_COMPACT: tl.constexpr = 128 if DEFER_SORT else 2048
    COMPACT: tl.constexpr = offsets.shape[0] >= MIN_COMPACT and K > 1
    if COMPACT:
        key, offsets = _compact_topk(key, offsets, count, valid, ids, keys, BITS, K)
    if DEFER_SORT and COMPACT:
        indices, selected = offsets, key
    else:
        packed = (key.to(PACKED) << BITS) | (65535 - offsets).to(PACKED)
        if K == 1:
            winners = tl.max(packed, axis=0).expand_dims(0)
        else:
            winners = tl.topk(packed, K)
        indices = 65535 - (winners & 65535).to(tl.int32)
        selected = (winners >> BITS).to(tl.int32)
    original = tl.where(selected < 0, selected ^ MAGNITUDE, selected)
    return indices.to(tl.int64), original.to(INT).to(DTYPE, bitcast=True).to(tl.float32)


@triton.jit(
    do_not_specialize=[
        "logits_vocab_size",
        "table_vocab_size",
        "vocab_offset",
        "pair_count",
        "first_count",
        "prefix1_value_count",
        "prefix2_value_count",
        "logits_row_stride",
        "logits_vocab_stride",
        "prefix_stride",
        "temperature_count",
        "top_k",
    ]
)
def _fused_topk_kernel(
    logits,
    candidate_logits,
    denominator_stats,
    prefixes,
    trie_ids,
    first_offsets,
    first_ids,
    prefix1_offsets,
    prefix1_values,
    pair_keys,
    prefix2_offsets,
    prefix2_values,
    temperatures,
    output_ids,
    output_logprobs,
    output_wire_logprobs,
    output_valid_mask,
    valid_counts,
    prefill_status,
    prefill_payload,
    logits_vocab_size,
    table_vocab_size,
    vocab_offset,
    pair_count,
    first_count,
    prefix1_value_count,
    prefix2_value_count,
    logits_row_stride,
    logits_vocab_stride,
    candidate_row_stride,
    prefix_stride,
    temperature_count,
    top_k,
    WRITE_WIRE_LOGPROBS: tl.constexpr,
    PACK_PREFILL_RESULT: tl.constexpr,
    TRIE_COUNT: tl.constexpr,
    step: tl.constexpr,
    device_step,
    DEVICE_STEP: tl.constexpr,
    PRECOMPUTED: tl.constexpr,
    BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    WINDOW_BLOCK: tl.constexpr,
    PAIR_BLOCK: tl.constexpr = 0,
    state_buffers=None,
    state_width=0,
    DEFER_SORT: tl.constexpr = False,
    PREFETCH_ROOT: tl.constexpr = False,
    SHARED_ROOT_LAYOUT: tl.constexpr = False,
):
    if DEVICE_STEP:
        step = tl.minimum(tl.maximum(tl.load(device_step), 0), 2)
    row = tl.program_id(0)
    # On a wide root, overlap the first window loads with candidate
    # lookup and radix selection. Keep Decode's register footprint small.
    leading = None
    if PREFETCH_ROOT:
        ptr = logits + row * logits_row_stride
        leading = (
            _load_window_pair(ptr, logits_vocab_size, logits_vocab_stride, 0, WINDOW_BLOCK),
            _load_window_pair(ptr, logits_vocab_size, logits_vocab_stride, 2, WINDOW_BLOCK),
        )
    offsets, begin, degree, token, candidate_mask = _lookup_constraint_tokens(
        prefixes,
        trie_ids,
        first_offsets,
        first_ids,
        prefix1_offsets,
        prefix1_values,
        pair_keys,
        prefix2_offsets,
        prefix2_values,
        row,
        prefix_stride,
        table_vocab_size,
        pair_count,
        first_count,
        step,
        TRIE_COUNT,
        BLOCK,
        PAIR_BLOCK,
        state_buffers,
        state_width,
        top_k,
    )
    local_token = token.to(tl.int64) - vocab_offset
    token_in_window = (local_token >= 0) & (local_token < logits_vocab_size)
    candidate_mask = candidate_mask & token_in_window
    valid_degree = tl.sum(candidate_mask, axis=0)
    if PRECOMPUTED:
        score = tl.load(
            candidate_logits + row * candidate_row_stride + offsets,
            mask=candidate_mask,
            other=-float("inf"),
        ).to(tl.float32)
    else:
        score = tl.load(
            logits + row * logits_row_stride + local_token * logits_vocab_stride,
            mask=candidate_mask,
            other=-float("inf"),
        ).to(tl.float32)
    temperature_index = tl.where(temperature_count == 1, 0, row)
    temperature = tl.load(
        temperatures + temperature_index,
        mask=temperature_count > 0,
        other=1.0,
    )
    temperature = tl.where(temperature == 0.0, 1.0, temperature)
    raw = score
    score = score / temperature
    score = tl.where(score == score, score, -float("inf"))
    row_max = tl.max(score, axis=0)
    normalizable = (valid_degree > 0) & (row_max != -float("inf"))

    # Finish ranking before the denominator loop so wide rows need only
    # keep their K survivors live across the reductions.
    score = tl.where(score == 0.0, 0.0, score)
    count = tl.minimum(top_k, valid_degree)
    ids = output_ids + row * top_k
    keys = (output_logprobs + row * top_k).to(tl.pointer_type(tl.int32))
    # A stage can have fewer legal edges than output slots. Rank only its
    # own bucket and expand the result under the output mask below.
    RANK_BLOCK: tl.constexpr = min(BLOCK, OUTPUT_BLOCK)
    # A request-level Beam selection will rank these candidates. If
    # every edge fits and is in the window, CSR order already suffices.
    if DEFER_SORT and BLOCK <= 1024 and RANK_BLOCK > 1 and degree == count:
        lanes = tl.arange(0, RANK_BLOCK)
        selected_offsets = lanes.to(tl.int64)
        selected_scores = tl.gather(score, lanes, axis=0)
    # Decode often has only a few legal children, even for a large
    # catalog. Rank a small prefix and let valid_output mask the tail.
    elif not DEFER_SORT and RANK_BLOCK >= 8 and BLOCK <= 1024 and degree <= 8:
        lanes = tl.arange(0, 8)
        short_scores = tl.gather(score, lanes, axis=0)
        short_mask = tl.gather(candidate_mask.to(tl.int32), lanes, axis=0) != 0
        best_offsets, best_scores = _rank_candidates(
            short_scores, short_mask, lanes, count, ids, keys, tl.float32, 8
        )
        ranks = tl.arange(0, RANK_BLOCK) % 8
        selected_offsets = tl.gather(best_offsets, ranks, axis=0)
        selected_scores = tl.gather(best_scores, ranks, axis=0)
    # Scaling up distinct FP16/BF16 values by a normal positive divisor
    # preserves their order in FP32, except at overflow. Rank the original
    # bits with zeros and nonfinite results canonicalized, then scale only
    # the survivors back to their exact FP32 scores. Other cases can tie.
    elif logits.dtype.element_ty != tl.float32 and (temperature >= 2.0**-126) & (
        temperature <= 1.0
    ):
        ranking = tl.where(tl.abs(score) == float("inf"), score, raw)
        ranking = tl.where(score == 0.0, 0.0, ranking)
        selected_offsets, selected_scores = _rank_candidates(
            ranking,
            candidate_mask,
            offsets,
            count,
            ids,
            keys,
            logits.dtype.element_ty,
            RANK_BLOCK,
            DEFER_SORT,
        )
        selected_scores = selected_scores / temperature
    else:
        selected_offsets, selected_scores = _rank_candidates(
            score, candidate_mask, offsets, count, ids, keys, tl.float32, RANK_BLOCK, DEFER_SORT
        )

    # The full-window denominator keeps scores comparable across parents.
    full_denominator = 0.0
    if PRECOMPUTED:
        window_max = tl.load(denominator_stats + row * 2)
        window_sum = tl.load(denominator_stats + row * 2 + 1)
        full_denominator = tl.where(
            window_max != -float("inf"),
            window_max + tl.log(window_sum),
            0.0,
        )
    elif valid_degree > 0:
        ptr = logits + row * logits_row_stride
        # With equal root and window sizes, Triton can share the root ID
        # load's vector layout across all three scans. A 2-D reduction
        # breaks that sharing and changes the FP32 addition order.
        if SHARED_ROOT_LAYOUT:
            maximum = tl.full((), -float("inf"), tl.float32)
            total = tl.zeros((), tl.float32)
            maximum, total = _scan_window(
                ptr,
                logits_vocab_size,
                logits_vocab_stride,
                temperature,
                maximum,
                total,
                WINDOW_BLOCK,
            )
            full_denominator = tl.where(maximum != -float("inf"), maximum + tl.log(total), 0.0)
        # The runtime stride is intentionally not a launch specialization.
        # Let the common contiguous scan use unit-stride address arithmetic.
        elif not PREFETCH_ROOT and logits_vocab_stride == 1:
            full_denominator = _window_denominator(
                ptr, logits_vocab_size, 1, temperature, leading, WINDOW_BLOCK
            )
        else:
            full_denominator = _window_denominator(
                ptr, logits_vocab_size, logits_vocab_stride, temperature, leading, WINDOW_BLOCK
            )
    denominator = tl.where(normalizable, full_denominator, 0.0)
    offsets = tl.arange(0, OUTPUT_BLOCK)
    output_mask = offsets < top_k
    valid_output = output_mask & (offsets < valid_degree)
    if RANK_BLOCK < OUTPUT_BLOCK:
        shape: tl.constexpr = (OUTPUT_BLOCK // RANK_BLOCK, RANK_BLOCK)
        selected_offsets = tl.reshape(
            tl.broadcast_to(selected_offsets[None, :], shape), (OUTPUT_BLOCK,)
        )
        selected_scores = tl.reshape(
            tl.broadcast_to(selected_scores[None, :], shape), (OUTPUT_BLOCK,)
        )
    if step == 0:
        default_token = tl.load(first_ids, mask=first_count > 0, other=0)
        first_begin = begin if TRIE_COUNT > 1 else 0
        selected_tokens = tl.load(
            first_ids + first_begin + selected_offsets,
            mask=valid_output,
            other=default_token,
        )
    elif step == 1:
        if state_buffers is not None and state_width > 0:
            # The same absolute edge indexes prefix1_values and the
            # next level's row offsets across all roots in the artifact.
            tl.store(
                state_buffers[0] + row * top_k + offsets,
                tl.where(valid_output, begin + selected_offsets, -1),
                mask=output_mask,
            )
        default_token = tl.load(prefix1_values, mask=prefix1_value_count > 0, other=0)
        selected_tokens = tl.load(
            prefix1_values + begin + selected_offsets,
            mask=valid_output,
            other=default_token,
        )
    else:
        default_token = tl.load(prefix2_values, mask=prefix2_value_count > 0, other=0)
        selected_tokens = tl.load(
            prefix2_values + begin + selected_offsets,
            mask=valid_output,
            other=default_token,
        )
    output_offsets = row * top_k + offsets
    tl.store(output_ids + output_offsets, selected_tokens, mask=output_mask)
    selected_logprobs = selected_scores - denominator
    tl.store(
        output_logprobs + output_offsets,
        tl.where(valid_output, selected_logprobs, -1.0e20),
        mask=output_mask,
    )
    if WRITE_WIRE_LOGPROBS:
        tl.store(
            output_wire_logprobs + output_offsets,
            tl.where(valid_output, selected_logprobs, -float("inf")),
            mask=output_mask,
        )
    tl.store(output_valid_mask + output_offsets, valid_output, mask=output_mask)
    tl.store(valid_counts + row, valid_degree)
    if PACK_PREFILL_RESULT:
        active_count = tl.num_programs(0) * top_k
        payload_token = tl.where(valid_output, selected_tokens, 0).to(tl.int32)
        payload_score = tl.where(valid_output, selected_logprobs, -float("inf"))
        payload_score_bits = payload_score.to(tl.int32, bitcast=True)
        tl.store(prefill_payload + output_offsets, payload_token, mask=output_mask)
        tl.store(prefill_payload + active_count + output_offsets, 0, mask=output_mask)
        tl.store(
            prefill_payload + 2 * active_count + output_offsets,
            payload_score_bits,
            mask=output_mask,
        )
        tl.store(prefill_status + row, tl.where(valid_degree > 0, 0, 1))


def _require_cuda_contiguous(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype | tuple[torch.dtype, ...],
    ndim: int,
) -> None:
    allowed = dtype if isinstance(dtype, tuple) else (dtype,)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in allowed:
        expected = "/".join(str(item).removeprefix("torch.") for item in allowed)
        raise TypeError(f"{name} must use {expected}, got {tensor.dtype}")
    if tensor.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_inputs(
    logits: torch.Tensor,
    sequence_group: torch.Tensor,
    first_token_ids: torch.Tensor,
    prefix1_offsets: torch.Tensor,
    prefix1_values: torch.Tensor,
    prefix1_pair_keys: torch.Tensor,
    prefix2_value_offsets: torch.Tensor,
    prefix2_values: torch.Tensor,
    temperatures: torch.Tensor,
    current_step: int,
    top_k: int,
    max_prefix1_degree: int = 0,
    max_prefix2_degree: int = 0,
    vocab_offset: int = 0,
    table_vocab_size: int | None = None,
    trie_ids: torch.Tensor | None = None,
    first_token_offsets: torch.Tensor | None = None,
    max_first_degree: int = 0,
) -> tuple[int, int, torch.Tensor, int]:
    if logits.device.type != "cuda":
        raise ValueError(f"CUDA constrained Top-K requires CUDA logits, got {logits.device}")
    if logits.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"logits must use fp16/bf16 on CUDA, got {logits.dtype}")
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D, got shape {tuple(logits.shape)}")
    rows, logits_vocab_size = logits.shape
    if rows <= 0 or logits_vocab_size <= 0:
        raise ValueError("logits rows and vocabulary width must be positive")
    if logits.stride(0) <= 0 or logits.stride(1) <= 0:
        raise ValueError(
            f"logits must have positive row and vocabulary strides, got {tuple(logits.stride())}"
        )
    if isinstance(vocab_offset, bool) or not isinstance(vocab_offset, int):
        raise TypeError("vocab_offset must be an int")
    if vocab_offset < 0:
        raise ValueError("vocab_offset must be non-negative")
    if table_vocab_size is None:
        table_vocab_size = logits_vocab_size
    if isinstance(table_vocab_size, bool) or not isinstance(table_vocab_size, int):
        raise TypeError("table_vocab_size must be an int or None")
    if table_vocab_size <= 0:
        raise ValueError("table_vocab_size must be positive")
    if vocab_offset + logits_vocab_size > table_vocab_size:
        raise ValueError(
            "logits vocabulary window must fit inside table_vocab_size: "
            f"offset={vocab_offset}, logits_vocab={logits_vocab_size}, "
            f"table_vocab_size={table_vocab_size}"
        )
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an int")
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be in [1, {MAX_TOP_K}], got {top_k}")
    if isinstance(current_step, bool) or not isinstance(current_step, int):
        raise TypeError("current_step must be an int")
    if current_step not in (0, 1, 2):
        raise ValueError(f"unsupported current_step={current_step}")
    if sequence_group.device != logits.device:
        raise ValueError("sequence_group must be on the logits device")
    if sequence_group.dtype != torch.int32:
        raise TypeError("sequence_group must use torch.int32")
    if sequence_group.ndim not in (2, 3):
        raise ValueError("sequence_group must be 2-D or 3-D")
    if not sequence_group.is_contiguous():
        raise ValueError("sequence_group must be contiguous")
    required_prefix = current_step
    if sequence_group.shape[-1] < required_prefix:
        raise ValueError("sequence_group does not contain the requested prefix")
    prefix_rows = sequence_group.shape[0]
    if sequence_group.ndim == 3:
        prefix_rows *= sequence_group.shape[1]
    if prefix_rows != rows:
        raise ValueError("sequence_group row count must match logits")
    flat_prefixes = sequence_group.view(prefix_rows, sequence_group.shape[-1])

    table_specs = (
        ("first_token_ids", first_token_ids, torch.int32),
        ("prefix1_offsets", prefix1_offsets, torch.int32),
        ("prefix1_values", prefix1_values, torch.int32),
        ("prefix1_pair_keys", prefix1_pair_keys, torch.int64),
        ("prefix2_value_offsets", prefix2_value_offsets, torch.int32),
        ("prefix2_values", prefix2_values, torch.int32),
    )
    for name, tensor, dtype in table_specs:
        _require_cuda_contiguous(name, tensor, device=logits.device, dtype=dtype, ndim=1)
    trie_count = 1
    if first_token_offsets is not None:
        _require_cuda_contiguous(
            "first_token_offsets",
            first_token_offsets,
            device=logits.device,
            dtype=torch.int32,
            ndim=1,
        )
        trie_count = first_token_offsets.numel() - 1
        if trie_count < 1:
            raise ValueError("first_token_offsets must contain at least two entries")
    if trie_ids is not None:
        _require_cuda_contiguous(
            "trie_ids", trie_ids, device=logits.device, dtype=torch.int32, ndim=1
        )
        if trie_ids.numel() != rows:
            raise ValueError("trie_ids must contain one ID per logits row")
        if bool(((trie_ids < 0) | (trie_ids >= trie_count)).any()):
            raise ValueError("trie_id is outside the constraint table")
    elif trie_count > 1:
        raise ValueError("multi-trie selection requires trie_ids")
    if prefix1_offsets.numel() != trie_count * table_vocab_size + 1:
        raise ValueError("prefix1_offsets must contain trie_count * table_vocab_size + 1 entries")
    if prefix2_value_offsets.numel() != prefix1_pair_keys.numel() + 1:
        raise ValueError("prefix2_value_offsets must contain pair_count + 1 entries")
    _require_cuda_contiguous(
        "temperatures", temperatures, device=logits.device, dtype=torch.float32, ndim=1
    )
    if temperatures.numel() not in (1, rows):
        raise ValueError("temperatures must contain one value or one value per row")
    for name, degree in (
        ("max_first_degree", max_first_degree),
        ("max_prefix1_degree", max_prefix1_degree),
        ("max_prefix2_degree", max_prefix2_degree),
    ):
        if isinstance(degree, bool) or not isinstance(degree, int):
            raise TypeError(f"{name} must be an int")
        if degree < 0:
            raise ValueError(f"{name} must be non-negative")
    if current_step == 0:
        candidate_count = max_first_degree if trie_count > 1 else first_token_ids.numel()
        if trie_count > 1 and candidate_count == 0:
            raise ValueError("max_first_degree must be provided for multi-trie step 0")
    elif current_step == 1:
        if prefix1_values.numel() and max_prefix1_degree == 0:
            raise ValueError("max_prefix1_degree must be provided for CUDA step 1")
        candidate_count = max_prefix1_degree
    else:
        if prefix2_values.numel() and max_prefix2_degree == 0:
            raise ValueError("max_prefix2_degree must be provided for CUDA step 2")
        candidate_count = max_prefix2_degree
    width = max(top_k, candidate_count, 1)
    block = triton.next_power_of_2(width)
    if block > MAX_SORT_BLOCK:
        raise ValueError(
            f"candidate degree requires sort block {block}, above supported {MAX_SORT_BLOCK}"
        )
    return rows, block, flat_prefixes, table_vocab_size


def _validate_outputs(
    logits: torch.Tensor,
    rows: int,
    top_k: int,
    out_token_ids: torch.Tensor,
    out_logprobs: torch.Tensor,
    out_valid_mask: torch.Tensor,
    out_valid_counts: torch.Tensor,
) -> None:
    outputs = (
        ("out_token_ids", out_token_ids, torch.int32, (rows, top_k)),
        ("out_logprobs", out_logprobs, torch.float32, (rows, top_k)),
        ("out_valid_mask", out_valid_mask, torch.bool, (rows, top_k)),
        ("out_valid_counts", out_valid_counts, torch.int32, (rows,)),
    )
    for name, tensor, dtype, shape in outputs:
        if tensor.device != logits.device:
            raise ValueError(f"{name} must be on {logits.device}")
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must use {dtype}")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")


def _validate_nonoverlapping_outputs(outputs: tuple[tuple[str, torch.Tensor], ...]) -> None:
    """Reject write/write aliasing between contiguous caller-owned outputs."""

    ranges: list[tuple[str, torch.device, int, int]] = []
    for name, tensor in outputs:
        begin = int(tensor.data_ptr())
        end = begin + int(tensor.numel()) * int(tensor.element_size())
        for other_name, other_device, other_begin, other_end in ranges:
            if tensor.device == other_device and begin < other_end and other_begin < end:
                raise ValueError(f"{name} must not overlap {other_name}")
        ranges.append((name, tensor.device, begin, end))


@triton.jit(
    do_not_specialize=[
        "logits_vocab_size",
        "table_vocab_size",
        "vocab_offset",
        "pair_count",
        "first_count",
        "prefix1_value_count",
        "prefix2_value_count",
        "logits_row_stride",
        "logits_vocab_stride",
        "prefix_stride",
        "temperature_count",
        "top_k",
        "state_width",
    ]
)
def _stage_topk_kernel(
    pointers,
    logits_vocab_size,
    table_vocab_size,
    vocab_offset,
    pair_count,
    first_count,
    prefix1_value_count,
    prefix2_value_count,
    logits_row_stride,
    logits_vocab_stride,
    prefix_stride,
    temperature_count,
    top_k,
    device_step,
    state_buffers,
    state_width,
    WRITE_WIRE_LOGPROBS: tl.constexpr,
    PACK_PREFILL_RESULT: tl.constexpr,
    TRIE_COUNT: tl.constexpr,
    DEFER_DECODE_SORT: tl.constexpr,
    BLOCKS: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    WINDOW_BLOCK: tl.constexpr,
):
    # Scalar specialization controls do not recurse into tuple arguments.
    # Keep strides and extents explicit, as in the original kernel, so the
    # compiler retains its normalization reduction layout and fp32 rounding.
    # The device remains authoritative, including stopped/error states. Each
    # branch covers its complete stage degree; no Host prediction truncates it.
    stage = tl.minimum(tl.maximum(tl.load(device_step), 0), 2)
    if stage == 0:
        _fused_topk_kernel(
            *pointers,
            logits_vocab_size,
            table_vocab_size,
            vocab_offset,
            pair_count,
            first_count,
            prefix1_value_count,
            prefix2_value_count,
            logits_row_stride,
            logits_vocab_stride,
            0,  # Unused streamed candidate row stride.
            prefix_stride,
            temperature_count,
            top_k,
            WRITE_WIRE_LOGPROBS=WRITE_WIRE_LOGPROBS,
            PACK_PREFILL_RESULT=PACK_PREFILL_RESULT,
            TRIE_COUNT=TRIE_COUNT,
            step=0,
            device_step=None,
            DEVICE_STEP=False,
            PRECOMPUTED=False,
            BLOCK=BLOCKS[0],
            # A 4096-wide root has enough ranking work to hide the loads.
            # Larger roots need those registers for the candidate keys.
            PREFETCH_ROOT=BLOCKS[0] == 4096,
            SHARED_ROOT_LAYOUT=BLOCKS[0] == WINDOW_BLOCK,
            OUTPUT_BLOCK=OUTPUT_BLOCK,
            WINDOW_BLOCK=WINDOW_BLOCK,
        )
    elif stage == 1:
        _fused_topk_kernel(
            *pointers,
            logits_vocab_size,
            table_vocab_size,
            vocab_offset,
            pair_count,
            first_count,
            prefix1_value_count,
            prefix2_value_count,
            logits_row_stride,
            logits_vocab_stride,
            0,  # Unused streamed candidate row stride.
            prefix_stride,
            temperature_count,
            top_k,
            WRITE_WIRE_LOGPROBS=WRITE_WIRE_LOGPROBS,
            PACK_PREFILL_RESULT=PACK_PREFILL_RESULT,
            TRIE_COUNT=TRIE_COUNT,
            step=1,
            device_step=None,
            DEVICE_STEP=False,
            PRECOMPUTED=False,
            BLOCK=BLOCKS[1],
            DEFER_SORT=DEFER_DECODE_SORT,
            SHARED_ROOT_LAYOUT=BLOCKS[0] == WINDOW_BLOCK,
            state_buffers=state_buffers,
            state_width=state_width,
            OUTPUT_BLOCK=OUTPUT_BLOCK,
            WINDOW_BLOCK=WINDOW_BLOCK,
        )
    else:
        _fused_topk_kernel(
            *pointers,
            logits_vocab_size,
            table_vocab_size,
            vocab_offset,
            pair_count,
            first_count,
            prefix1_value_count,
            prefix2_value_count,
            logits_row_stride,
            logits_vocab_stride,
            0,  # Unused streamed candidate row stride.
            prefix_stride,
            temperature_count,
            top_k,
            WRITE_WIRE_LOGPROBS=WRITE_WIRE_LOGPROBS,
            PACK_PREFILL_RESULT=PACK_PREFILL_RESULT,
            TRIE_COUNT=TRIE_COUNT,
            step=2,
            device_step=None,
            DEVICE_STEP=False,
            PRECOMPUTED=False,
            BLOCK=BLOCKS[2],
            DEFER_SORT=DEFER_DECODE_SORT,
            SHARED_ROOT_LAYOUT=BLOCKS[0] == WINDOW_BLOCK,
            state_buffers=state_buffers,
            state_width=state_width,
            PAIR_BLOCK=BLOCKS[1],
            OUTPUT_BLOCK=OUTPUT_BLOCK,
            WINDOW_BLOCK=WINDOW_BLOCK,
        )


def _launch_rec_constrained_topk_cuda_out(
    logits: torch.Tensor,
    first_token_ids: torch.Tensor,
    prefix1_offsets: torch.Tensor,
    prefix1_values: torch.Tensor,
    prefix1_pair_keys: torch.Tensor,
    prefix2_value_offsets: torch.Tensor,
    prefix2_values: torch.Tensor,
    temperatures: torch.Tensor,
    current_step: int,
    top_k: int,
    out_token_ids: torch.Tensor,
    out_logprobs: torch.Tensor,
    out_valid_mask: torch.Tensor,
    out_valid_counts: torch.Tensor,
    vocab_offset: int,
    out_wire_logprobs: torch.Tensor | None,
    out_prefill_status: torch.Tensor | None = None,
    out_prefill_payload: torch.Tensor | None = None,
    *,
    device_step: torch.Tensor | None = None,
    stage_blocks: tuple[int, ...] | None = None,
    defer_decode_sort: bool = False,
    state_buffers: tuple[torch.Tensor, torch.Tensor] | None = None,
    rows: int,
    block: int,
    flat_prefixes: torch.Tensor,
    table_vocab_size: int,
    trie_ids: torch.Tensor | None = None,
    first_token_offsets: torch.Tensor | None = None,
    candidate_logits: torch.Tensor | None = None,
    denominator_stats: torch.Tensor | None = None,
    logits_vocab_size_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (candidate_logits is None) != (denominator_stats is None):
        raise ValueError("streamed candidates and denominator stats must be supplied together")
    if stage_blocks is not None:
        if candidate_logits is not None:
            raise ValueError("streamed candidates cannot use stage-specialized full logits")
        output_block = triton.next_power_of_2(top_k)
        if block >= 4096 and 1 < output_block < 32:
            # Each width compiles all three SID branches for both register
            # limits. Share a warp-sized bucket for small non-greedy widths.
            # The row stride, cutoff rank and store masks still use top_k.
            output_block = 32
            stage_blocks = tuple(max(size, output_block) for size in stage_blocks)
        _stage_topk_kernel[(rows,)](
            (
                logits,
                logits,  # Unused candidate logits in this specialization.
                logits,  # Unused denominator stats.
                flat_prefixes,
                trie_ids if trie_ids is not None else flat_prefixes,
                first_token_offsets if first_token_offsets is not None else prefix1_offsets,
                first_token_ids,
                prefix1_offsets,
                prefix1_values,
                prefix1_pair_keys,
                prefix2_value_offsets,
                prefix2_values,
                temperatures,
                out_token_ids,
                out_logprobs,
                out_wire_logprobs if out_wire_logprobs is not None else out_logprobs,
                out_valid_mask,
                out_valid_counts,
                out_prefill_status if out_prefill_status is not None else out_valid_counts,
                out_prefill_payload if out_prefill_payload is not None else out_token_ids,
            ),
            logits.shape[1],
            table_vocab_size,
            vocab_offset,
            prefix1_pair_keys.numel(),
            first_token_ids.numel(),
            prefix1_values.numel(),
            prefix2_values.numel(),
            logits.stride(0),
            logits.stride(1),
            flat_prefixes.shape[1],
            temperatures.numel(),
            top_k,
            device_step,
            state_buffers if state_buffers is not None else (out_token_ids, out_valid_counts),
            state_buffers[1].shape[1] if state_buffers is not None else 0,
            WRITE_WIRE_LOGPROBS=out_wire_logprobs is not None,
            PACK_PREFILL_RESULT=out_prefill_status is not None and out_prefill_payload is not None,
            TRIE_COUNT=1 if first_token_offsets is None else first_token_offsets.numel() - 1,
            DEFER_DECODE_SORT=defer_decode_sort,
            BLOCKS=stage_blocks,
            OUTPUT_BLOCK=output_block,
            WINDOW_BLOCK=CONSTRAINED_SLICE_ALIGNMENT,
            num_warps=8 if block >= 2048 else 4,
            maxnreg=_stage_register_limit(rows, block),
        )
        return out_token_ids, out_logprobs, out_valid_mask, out_valid_counts
    _fused_topk_kernel[(rows,)](
        logits,
        candidate_logits if candidate_logits is not None else logits,
        denominator_stats if denominator_stats is not None else logits,
        flat_prefixes,
        trie_ids if trie_ids is not None else flat_prefixes,
        first_token_offsets if first_token_offsets is not None else prefix1_offsets,
        first_token_ids,
        prefix1_offsets,
        prefix1_values,
        prefix1_pair_keys,
        prefix2_value_offsets,
        prefix2_values,
        temperatures,
        out_token_ids,
        out_logprobs,
        out_wire_logprobs if out_wire_logprobs is not None else out_logprobs,
        out_valid_mask,
        out_valid_counts,
        out_prefill_status if out_prefill_status is not None else out_valid_counts,
        out_prefill_payload if out_prefill_payload is not None else out_token_ids,
        logits_vocab_size=(
            logits.shape[1] if logits_vocab_size_override is None else logits_vocab_size_override
        ),
        table_vocab_size=table_vocab_size,
        vocab_offset=vocab_offset,
        pair_count=prefix1_pair_keys.numel(),
        first_count=first_token_ids.numel(),
        prefix1_value_count=prefix1_values.numel(),
        prefix2_value_count=prefix2_values.numel(),
        logits_row_stride=logits.stride(0),
        logits_vocab_stride=logits.stride(1),
        candidate_row_stride=0 if candidate_logits is None else candidate_logits.stride(0),
        prefix_stride=flat_prefixes.shape[1],
        temperature_count=temperatures.numel(),
        top_k=top_k,
        WRITE_WIRE_LOGPROBS=out_wire_logprobs is not None,
        PACK_PREFILL_RESULT=(out_prefill_status is not None and out_prefill_payload is not None),
        TRIE_COUNT=1 if first_token_offsets is None else first_token_offsets.numel() - 1,
        step=current_step,
        device_step=device_step,
        DEVICE_STEP=device_step is not None,
        PRECOMPUTED=candidate_logits is not None and denominator_stats is not None,
        BLOCK=block,
        SHARED_ROOT_LAYOUT=block == CONSTRAINED_SLICE_ALIGNMENT,
        OUTPUT_BLOCK=triton.next_power_of_2(top_k),
        WINDOW_BLOCK=CONSTRAINED_SLICE_ALIGNMENT,
        num_warps=8 if block >= 2048 else 4,
    )
    return out_token_ids, out_logprobs, out_valid_mask, out_valid_counts


def select_constrained_slices_cuda_out(
    tiles: Iterable[tuple[int, torch.Tensor]],
    prefixes: torch.Tensor,
    tables: tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ],
    temperatures: torch.Tensor,
    current_step: int,
    top_k: int,
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    candidate_logits: torch.Tensor,
    denominator_stats: torch.Tensor,
    vocab_offset: int,
    vocab_size: int,
    table_vocab_size: int,
    device_step: torch.Tensor | None,
    trie_ids: torch.Tensor | None = None,
    first_token_offsets: torch.Tensor | None = None,
) -> None:
    """Consume contiguous, window-relative logits tiles in order before their reuse."""
    first_ids, first_offsets, _, pair_keys, _, _ = tables
    rows, block = candidate_logits.shape
    num_warps = 8 if block >= 2048 else 4
    trie_count = 1 if first_token_offsets is None else first_token_offsets.numel() - 1
    last_tile = None
    for start, tile in tiles:
        last_tile = tile
        _stream_constraint_logits_kernel[(rows,)](
            tile,
            candidate_logits,
            denominator_stats,
            prefixes,
            trie_ids if trie_ids is not None else prefixes,
            first_token_offsets if first_token_offsets is not None else first_offsets,
            *tables,
            temperatures,
            device_step if device_step is not None else prefixes,
            start,
            tile.shape[1],
            vocab_size,
            vocab_offset,
            prefix_stride=prefixes.stride(0),
            candidate_stride=candidate_logits.stride(0),
            table_vocab_size=table_vocab_size,
            pair_count=pair_keys.numel(),
            first_count=first_ids.numel(),
            temperature_count=temperatures.numel(),
            TRIE_COUNT=trie_count,
            step=current_step,
            DEVICE_STEP=device_step is not None,
            BLOCK=block,
            WINDOW_BLOCK=CONSTRAINED_SLICE_ALIGNMENT,
            num_warps=num_warps,
        )
    if last_tile is None:
        raise ValueError("streaming constrained Top-K requires at least one logits tile")
    _launch_rec_constrained_topk_cuda_out(
        last_tile,
        *tables,
        temperatures,
        current_step,
        top_k,
        *outputs,
        vocab_offset,
        None,
        device_step=device_step,
        rows=rows,
        block=block,
        flat_prefixes=prefixes,
        table_vocab_size=table_vocab_size,
        trie_ids=trie_ids,
        first_token_offsets=first_token_offsets,
        candidate_logits=candidate_logits,
        denominator_stats=denominator_stats,
        logits_vocab_size_override=vocab_size,
    )


def rec_constrained_topk_cuda_out(
    logits: torch.Tensor,
    sequence_group: torch.Tensor,
    first_token_ids: torch.Tensor,
    prefix1_offsets: torch.Tensor,
    prefix1_values: torch.Tensor,
    prefix1_pair_keys: torch.Tensor,
    prefix2_value_offsets: torch.Tensor,
    prefix2_values: torch.Tensor,
    temperatures: torch.Tensor,
    current_step: int,
    top_k: int,
    max_prefix1_degree: int,
    max_prefix2_degree: int,
    out_token_ids: torch.Tensor,
    out_logprobs: torch.Tensor,
    out_valid_mask: torch.Tensor,
    out_valid_counts: torch.Tensor,
    vocab_offset: int = 0,
    table_vocab_size: int | None = None,
    out_wire_logprobs: torch.Tensor | None = None,
    *,
    trie_ids: torch.Tensor | None = None,
    first_token_offsets: torch.Tensor | None = None,
    max_first_degree: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write constrained Top-K results into caller-owned CUDA tensors.

    Outputs must be disjoint from the input tensors. Wide rows reuse their
    output slots during selection, before the final token table reads.
    """

    rows, block, flat_prefixes, resolved_table_vocab_size = _validate_inputs(
        logits,
        sequence_group,
        first_token_ids,
        prefix1_offsets,
        prefix1_values,
        prefix1_pair_keys,
        prefix2_value_offsets,
        prefix2_values,
        temperatures,
        current_step,
        top_k,
        max_prefix1_degree,
        max_prefix2_degree,
        vocab_offset,
        table_vocab_size,
        trie_ids,
        first_token_offsets,
        max_first_degree,
    )
    _validate_outputs(
        logits,
        rows,
        top_k,
        out_token_ids,
        out_logprobs,
        out_valid_mask,
        out_valid_counts,
    )
    if out_wire_logprobs is not None:
        _require_cuda_contiguous(
            "out_wire_logprobs",
            out_wire_logprobs,
            device=logits.device,
            dtype=torch.float32,
            ndim=2,
        )
        if tuple(out_wire_logprobs.shape) != (rows, top_k):
            raise ValueError(
                "out_wire_logprobs must have shape "
                f"{(rows, top_k)}, got {tuple(out_wire_logprobs.shape)}"
            )
    writable_outputs = [
        ("out_token_ids", out_token_ids),
        ("out_logprobs", out_logprobs),
        ("out_valid_mask", out_valid_mask),
        ("out_valid_counts", out_valid_counts),
    ]
    if out_wire_logprobs is not None:
        writable_outputs.append(("out_wire_logprobs", out_wire_logprobs))
    _validate_nonoverlapping_outputs(tuple(writable_outputs))
    return _launch_rec_constrained_topk_cuda_out(
        logits,
        first_token_ids,
        prefix1_offsets,
        prefix1_values,
        prefix1_pair_keys,
        prefix2_value_offsets,
        prefix2_values,
        temperatures,
        current_step,
        top_k,
        out_token_ids,
        out_logprobs,
        out_valid_mask,
        out_valid_counts,
        vocab_offset,
        out_wire_logprobs,
        rows=rows,
        block=block,
        flat_prefixes=flat_prefixes,
        table_vocab_size=resolved_table_vocab_size,
        trie_ids=trie_ids,
        first_token_offsets=first_token_offsets,
    )


def _rec_constrained_topk_cuda_out_unchecked(
    logits: torch.Tensor,
    sequence_group: torch.Tensor,
    first_token_ids: torch.Tensor,
    prefix1_offsets: torch.Tensor,
    prefix1_values: torch.Tensor,
    prefix1_pair_keys: torch.Tensor,
    prefix2_value_offsets: torch.Tensor,
    prefix2_values: torch.Tensor,
    temperatures: torch.Tensor,
    current_step: int,
    top_k: int,
    max_prefix1_degree: int,
    max_prefix2_degree: int,
    out_token_ids: torch.Tensor,
    out_logprobs: torch.Tensor,
    out_valid_mask: torch.Tensor,
    out_valid_counts: torch.Tensor,
    vocab_offset: int,
    table_vocab_size: int,
    out_wire_logprobs: torch.Tensor | None,
    out_prefill_status: torch.Tensor | None = None,
    out_prefill_payload: torch.Tensor | None = None,
    device_step: torch.Tensor | None = None,
    specialize_steps: bool = False,
    *,
    defer_decode_sort: bool = False,
    state_buffers: tuple[torch.Tensor, torch.Tensor] | None = None,
    trie_ids: torch.Tensor | None = None,
    first_token_offsets: torch.Tensor | None = None,
    max_first_degree: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch on startup-validated CUDA tensors (Worker-internal).

    Only the Beam worker can defer per-parent Decode sorting. It ranks the
    entire request before exposing a result. Prefill always stays ordered.
    """

    rows = int(logits.shape[0])
    first_count = (
        max_first_degree
        if first_token_offsets is not None and first_token_offsets.numel() > 2
        else first_token_ids.numel()
    )
    candidate_count = (
        int(first_count)
        if current_step == 0
        else (int(max_prefix1_degree) if current_step == 1 else int(max_prefix2_degree))
    )
    if device_step is not None:
        candidate_count = max(first_count, max_prefix1_degree, max_prefix2_degree)
    block = triton.next_power_of_2(max(top_k, candidate_count, 1))
    stage_blocks = None
    if specialize_steps and device_step is not None:
        # Preserve the root layout and small-K launches. Decode can have
        # hundreds of parents but only a few legal edges per parent.
        decode_floor = top_k if top_k <= 256 else 32
        stage_blocks = (
            triton.next_power_of_2(max(top_k, first_count)),
            triton.next_power_of_2(max(decode_floor, max_prefix1_degree)),
            triton.next_power_of_2(max(decode_floor, max_prefix2_degree)),
        )
    flat_prefixes = sequence_group.view(rows, sequence_group.shape[-1])
    return _launch_rec_constrained_topk_cuda_out(
        logits,
        first_token_ids,
        prefix1_offsets,
        prefix1_values,
        prefix1_pair_keys,
        prefix2_value_offsets,
        prefix2_values,
        temperatures,
        current_step,
        top_k,
        out_token_ids,
        out_logprobs,
        out_valid_mask,
        out_valid_counts,
        vocab_offset,
        out_wire_logprobs,
        out_prefill_status,
        out_prefill_payload,
        device_step=device_step,
        stage_blocks=stage_blocks,
        defer_decode_sort=defer_decode_sort,
        state_buffers=state_buffers,
        rows=rows,
        block=block,
        flat_prefixes=flat_prefixes,
        table_vocab_size=table_vocab_size,
        trie_ids=trie_ids,
        first_token_offsets=first_token_offsets,
    )


def rec_constrained_topk_cuda(
    logits: torch.Tensor,
    sequence_group: torch.Tensor,
    first_token_ids: torch.Tensor,
    prefix1_offsets: torch.Tensor,
    prefix1_values: torch.Tensor,
    prefix1_pair_keys: torch.Tensor,
    prefix2_value_offsets: torch.Tensor,
    prefix2_values: torch.Tensor,
    temperatures: torch.Tensor,
    current_step: int,
    top_k: int,
    max_prefix1_degree: int = 0,
    max_prefix2_degree: int = 0,
    vocab_offset: int = 0,
    table_vocab_size: int | None = None,
    *,
    trie_ids: torch.Tensor | None = None,
    first_token_offsets: torch.Tensor | None = None,
    max_first_degree: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate and return int32 tokens, fp32 logprobs, mask, and counts."""

    rows, _, _, _ = _validate_inputs(
        logits,
        sequence_group,
        first_token_ids,
        prefix1_offsets,
        prefix1_values,
        prefix1_pair_keys,
        prefix2_value_offsets,
        prefix2_values,
        temperatures,
        current_step,
        top_k,
        max_prefix1_degree,
        max_prefix2_degree,
        vocab_offset,
        table_vocab_size,
        trie_ids,
        first_token_offsets,
        max_first_degree,
    )
    token_ids = torch.empty((rows, top_k), dtype=torch.int32, device=logits.device)
    logprobs = torch.empty((rows, top_k), dtype=torch.float32, device=logits.device)
    valid_mask = torch.empty((rows, top_k), dtype=torch.bool, device=logits.device)
    valid_counts = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    return rec_constrained_topk_cuda_out(
        logits,
        sequence_group,
        first_token_ids,
        prefix1_offsets,
        prefix1_values,
        prefix1_pair_keys,
        prefix2_value_offsets,
        prefix2_values,
        temperatures,
        current_step,
        top_k,
        max_prefix1_degree,
        max_prefix2_degree,
        token_ids,
        logprobs,
        valid_mask,
        valid_counts,
        vocab_offset,
        table_vocab_size,
        trie_ids=trie_ids,
        first_token_offsets=first_token_offsets,
        max_first_degree=max_first_degree,
    )


__all__ = [
    "CONSTRAINED_SLICE_ALIGNMENT",
    "INVALID_LOGIT",
    "MAX_SORT_BLOCK",
    "MAX_TOP_K",
    "validate_cuda_sort_capacity",
    "rec_constrained_topk_cuda",
    "rec_constrained_topk_cuda_out",
    "select_constrained_slices_cuda_out",
]
