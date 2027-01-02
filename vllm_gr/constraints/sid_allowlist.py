# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Translate ordinary OneRec component numbers to tokenizer symbols."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vllm_gr.v1.beam.batch_contracts import PackedSIDPayload

Sid = tuple[int, int, int]


@dataclass(frozen=True)
class PackedSIDs:
    """Request-major OneRec codes [N, 3] and exclusive boundaries [B + 1].

    Both arrays must be contiguous host int32. Their contents are borrowed
    until beam_search returns. No sorting, deduplication or padding is needed.
    """

    values: NDArray[np.int32]
    offsets: NDArray[np.int32]

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for array in (self.values, self.offsets):
            if (
                not isinstance(array, np.ndarray)
                or array.dtype != np.int32
                or not array.flags.c_contiguous
            ):
                raise ValueError("packed SID arrays must be contiguous int32")
        if self.values.ndim != 2 or self.values.shape[1] != 3:
            raise ValueError("expected SID values with shape [N, 3]")
        if not 1 <= len(self.values) <= 1 << 20:
            raise ValueError("expected between 1 and 1048576 SID rows")
        if self.values.min() < 0 or self.values.max() >= 8192:
            raise ValueError("expected OneRec component numbers in [0, 8192)")
        bounds = self.offsets
        if (
            bounds.ndim != 1
            or not 2 <= bounds.size <= 33
            or bounds[0] != 0
            or bounds[-1] != len(self.values)
            or np.any(bounds[1:] <= bounds[:-1])
        ):
            raise ValueError("offsets must partition all SIDs into nonempty groups")

    def snapshot(self) -> PackedSIDPayload:
        """Validate mutable arrays again before narrowing into an owned IPC frame."""
        self.validate()
        return PackedSIDPayload(self.values.astype(np.uint16), tuple(self.offsets.tolist()))

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @classmethod
    def from_lists(cls, groups: Sequence[Sequence[Sid]]) -> PackedSIDs:
        """Strict convenience adapter. A retriever can provide int32 arrays directly."""
        offsets = [0]
        rows: list[Sid] = []
        if not 1 <= len(groups) <= 32:
            raise ValueError("expected between 1 and 32 SID groups")
        for group in groups:
            if (
                not isinstance(group, Sequence)
                or len(group) == 0
                or len(rows) + len(group) > 1 << 20
            ):
                raise ValueError("SID groups must be nonempty and fit the batch row limit")
            for sid in group:
                if (
                    not isinstance(sid, (tuple, list))
                    or len(sid) != 3
                    or any(type(x) is not int or not 0 <= x < 8192 for x in sid)
                ):
                    raise ValueError("expected three OneRec component numbers in [0, 8192)")
                rows.append(sid)
            offsets.append(len(rows))
        return cls(
            np.asarray(rows, dtype=np.int32).reshape(-1, 3), np.asarray(offsets, dtype=np.int32)
        )
