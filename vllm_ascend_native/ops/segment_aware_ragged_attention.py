# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Eager softmax prefill for scoring adapters with explicit segment masks."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from pathlib import Path

import torch

from vllm_ascend_native.runtime.soc import ASCEND_950_SOC

_PAGE_SIZE = 128
# The 1024-candidate workload also has a prefix, interaction and suffix.
_MAX_SEGMENTS = 1024 + 3
_INT32_MAX = (1 << 31) - 1
_BINDING_ENV = "VLLM_GR_SEGMENT_ATTENTION_BINDING"
_OPP_VENDOR = "vllm_gr_segment_attention"


@cache
def _load_segment_attention():
    binding = os.environ.get(_BINDING_ENV)
    if not binding:
        raise RuntimeError(f"Set {_BINDING_ENV} to the built vLLM-GR segment attention binding")
    binding_path = Path(binding).resolve(strict=True)
    for entry in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if not entry:
            continue
        vendor = Path(entry)
        op_api = vendor / "op_api" / "lib" / "libcust_opapi.so"
        if vendor.name == _OPP_VENDOR and op_api.is_file():
            torch.ops.load_library(str(binding_path))
            return torch.ops.vllm_gr.segment_aware_ragged_attention, str(op_api.resolve())
    raise RuntimeError(f"Source the {_OPP_VENDOR} OPP package's bin/set_env.bash before starting")


@dataclass(frozen=True)
class SegmentPrefillMetadata:
    """Host metadata in request order, with logical offsets including cached tokens.

    Each request has the same rule sequence. In a multi-segment request,
    rule 1 (bidirectional visibility) is supported only in the second segment.
    A rule-2 row sees earlier segments and itself. Put independent single-token
    candidates in the same rule-2 segment to prevent visibility between candidates.
    """

    query_start_loc: tuple[int, ...]
    segment_offsets: tuple[tuple[int, ...], ...]
    segment_rules: tuple[int, ...]
    prefix_pages: tuple[tuple[int, ...], ...] = ()

    def _validate(self, tokens: int, cache_pages: int) -> tuple[int, ...]:
        starts = self.query_start_loc
        batch = len(starts) - 1
        if (
            batch < 1
            or len(self.segment_offsets) != batch
            or starts[0] != 0
            or starts[-1] != tokens
            or any(a >= b for a, b in pairwise(starts))
        ):
            raise ValueError("Invalid packed query offsets")
        if not 1 <= len(self.segment_rules) <= _MAX_SEGMENTS or any(
            rule not in (0, 1, 2) for rule in self.segment_rules
        ):
            raise ValueError(
                f"Segment rules must contain 1 to {_MAX_SEGMENTS} entries from {{0, 1, 2}}"
            )
        if len(self.segment_rules) > 1 and any(
            rule == 1 and index != 1 for index, rule in enumerate(self.segment_rules)
        ):
            raise ValueError(
                "Segment rule 1 is only supported in the second segment of a multi-segment request"
            )
        if self.prefix_pages and len(self.prefix_pages) != batch:
            raise ValueError("Prefix page table must have one row per request")

        prefix_lengths = []
        for row, offsets in enumerate(self.segment_offsets):
            pages = self.prefix_pages[row] if self.prefix_pages else ()
            prefix = len(pages) * _PAGE_SIZE
            if (
                len(offsets) != len(self.segment_rules) + 1
                or offsets[0] != 0
                or offsets[-1] > _INT32_MAX
                or any(a > b for a, b in pairwise(offsets))
                or offsets[-1] != prefix + starts[row + 1] - starts[row]
            ):
                raise ValueError(f"Invalid logical segment offsets for request {row}")
            if any(not 0 <= page < cache_pages for page in pages):
                raise ValueError(f"Invalid prefix cache page for request {row}")
            prefix_lengths.append(prefix)
        return tuple(prefix_lengths)


def _require_ascend950(device: torch.device) -> None:
    if device.type != "npu":
        raise ValueError("Segment-aware prefill requires an Ascend NPU tensor")
    if torch.npu.get_soc_version() != ASCEND_950_SOC:
        raise NotImplementedError("Segment-aware prefill requires Ascend 950")


def segment_aware_ragged_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: SegmentPrefillMetadata,
    *,
    scale: float,
    key_cache: torch.Tensor | None = None,
    value_cache: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the vLLM-GR Ascend C operator for a prepared scoring batch.

    Tensors use packed BF16 layout. The caller supplies a complete live suffix
    of each request and any already populated, read-only prefix pages. The
    input contract requires finite Q/K and V values in [-2, 2], including cache.
    """
    if (
        query.ndim != 3
        or not 1 <= query.shape[0] <= _INT32_MAX
        or query.shape[1] != 8
        or query.shape[2] not in (32, 64, 128)
        or key.ndim != 3
        or key.shape[0] != query.shape[0]
        or key.shape[1] not in (1, 2, 4, 8)
        or key.shape[2] != query.shape[2]
        or value.shape != key.shape
    ):
        raise ValueError("Expected packed Q [T, 8, D] and K/V [T, Hkv, D]")
    if not math.isfinite(scale) or abs(scale) > torch.finfo(torch.float32).max:
        raise ValueError("Scale must be finite in FP32")

    if (key_cache is None) != (value_cache is None):
        raise ValueError("Pass both prefix cache tensors together")
    data = (query, key, value)
    cache_pages = 0
    if key_cache is not None and value_cache is not None:
        if (
            key_cache.ndim != 4
            or key_cache.shape[0] < 1
            or key_cache.shape[1:] != (_PAGE_SIZE, *key.shape[1:])
            or value_cache.shape != key_cache.shape
        ):
            raise ValueError("Expected prefix K/V cache [pages, 128, Hkv, D]")
        data += (key_cache, value_cache)
        cache_pages = key_cache.shape[0]
    if any(t.dtype != torch.bfloat16 or t.device != query.device for t in data):
        raise ValueError("Q/K/V and KV cache must be BF16 on the same device")

    prefix_lens = metadata._validate(query.shape[0], cache_pages)
    _require_ascend950(query.device)
    op, op_api = _load_segment_attention()

    pages = metadata.prefix_pages or ((),) * len(prefix_lens)
    width = max(1, max(map(len, pages)))
    page_table = tuple(row + (-1,) * (width - len(row)) for row in pages)
    if key_cache is None or value_cache is None:
        # The ACLNN interface requires nonempty placeholders for a cold batch.
        key_cache = value_cache = key.new_empty((1, _PAGE_SIZE, *key.shape[1:]))

    device = query.device
    return op(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        torch.tensor(metadata.query_start_loc, dtype=torch.int32, device=device),
        torch.tensor(metadata.segment_offsets, dtype=torch.int32, device=device),
        torch.tensor(metadata.segment_rules, dtype=torch.int32, device=device),
        torch.tensor(prefix_lens, dtype=torch.int32, device=device),
        key_cache.contiguous(),
        value_cache.contiguous(),
        torch.tensor(page_table, dtype=torch.int32, device=device),
        torch.tensor(scale, dtype=torch.float32, device=device),
        op_api,
    )
