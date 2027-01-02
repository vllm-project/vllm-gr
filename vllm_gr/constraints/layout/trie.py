# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Device-independent fixed-depth Trie. An edge index is the next node ID."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vllm_gr.config.models import TRIE_TABLE_FORMAT
from vllm_gr.constraints.table import ConstraintTableMetadata

from .protocol import LayoutMeta

Level = tuple[NDArray[np.int32], NDArray[np.int32]]


@dataclass(frozen=True)
class TrieLayout:
    metadata: ConstraintTableMetadata
    levels: tuple[Level, ...]

    @classmethod
    def from_paths(
        cls,
        paths: NDArray[np.int32],
        *,
        vocab_size: int,
        tokenizer_digest: str,
        artifact_digest: str,
    ) -> TrieLayout:
        """Group sorted (root, token...) rows by their complete prefixes."""
        if paths.ndim != 2 or len(paths) == 0 or paths.shape[1] < 4 or paths.dtype != np.int32:
            raise ValueError(
                "expected nonempty int32 Trie paths with root and at least three tokens"
            )
        if paths[:, 1:].min() < 0 or paths[:, 1:].max() >= vocab_size:
            raise ValueError("Trie token outside vocabulary")
        roots = paths[:, 0]
        if roots[0] != 0 or (np.diff(roots.astype(np.int64)) > 1).any():
            raise ValueError("Trie root IDs must be contiguous from zero")
        if (roots[1:] < roots[:-1]).any():
            raise ValueError("Trie paths must be sorted")
        same = roots[1:] == roots[:-1]
        levels: list[Level] = []
        for values in paths.T[1:]:
            if (same & (values[1:] < values[:-1])).any():
                raise ValueError("Trie paths must be sorted")
            starts = np.r_[True, ~same]
            same &= values[1:] == values[:-1]
            edges = np.r_[True, ~same]
            tokens = values[edges]
            offsets = np.r_[np.flatnonzero(starts[edges]), len(tokens)].astype(np.int32)
            offsets.flags.writeable = tokens.flags.writeable = False
            levels.append((offsets, tokens))
        if same.any():
            raise ValueError("duplicate Trie path")
        degrees = tuple(int(np.diff(offsets).max()) for offsets, _ in levels)
        metadata = ConstraintTableMetadata(
            format=TRIE_TABLE_FORMAT,
            artifact_digest=artifact_digest,
            tokenizer_digest=tokenizer_digest,
            vocab_size=vocab_size,
            max_prefix1_degree=degrees[1],
            max_prefix2_degree=degrees[2],
            total_bytes=paths.nbytes,
            trie_count=int(roots[-1]) + 1,
            depth=len(levels),
            max_degrees=degrees,
        )
        layout = cls(metadata, tuple(levels))
        layout.validate()
        return layout

    @property
    def meta(self) -> LayoutMeta:
        m = self.metadata
        return LayoutMeta(
            m.format,
            m.depth,
            m.trie_count,
            m.vocab_size,
            m.max_prefix1_degree,
            m.max_prefix2_degree,
            m.max_degrees,
        )

    def validate(self) -> None:
        if (
            len(self.levels) != self.metadata.depth
            or len(self.metadata.max_degrees) != self.metadata.depth
        ):
            raise ValueError("Trie depth mismatch")
        nodes = self.metadata.trie_count
        for (offsets, tokens), degree in zip(self.levels, self.metadata.max_degrees, strict=True):
            widths = np.diff(offsets)
            if (
                len(offsets) != nodes + 1
                or offsets[0] != 0
                or offsets[-1] != len(tokens)
                or (widths <= 0).any()
                or widths.max() != degree
            ):
                raise ValueError("invalid Trie transitions")
            nodes = len(tokens)

    def root_key(self, trie_id: int) -> int:
        if type(trie_id) is not int or not 0 <= trie_id < self.metadata.trie_count:
            raise ValueError("trie_id is outside the constraint table")
        return trie_id

    def table_set(self, trie_id: int) -> tuple[Level, ...]:
        """Rebase the contiguous subtree of one root without changing the artifact."""
        start = self.root_key(trie_id)
        end = start + 1
        levels = []
        for offsets, tokens in self.levels:
            rows = offsets[start : end + 1]
            start, end = int(rows[0]), int(rows[-1])
            levels.append((rows - start, tokens[start:end]))
        return tuple(levels)

    def candidate_counts(
        self, prefixes: np.ndarray, step: int, roots: np.ndarray | None = None
    ) -> np.ndarray:
        if type(step) is not int or not 0 <= step < self.metadata.depth:
            raise ValueError("invalid Trie step")
        if prefixes.ndim != 2 or prefixes.shape[1] < step or prefixes.dtype.kind not in "iu":
            raise ValueError("invalid Trie prefixes")
        rows = len(prefixes)
        if roots is None:
            if self.metadata.trie_count != 1:
                raise ValueError("multiple Tries require roots")
            roots = np.zeros(rows, dtype=np.int32)
        if roots.shape != (rows,) or roots.dtype.kind not in "iu":
            raise ValueError("expected one integer root per row")
        counts = np.zeros(rows, dtype=np.int64)
        for row, root in enumerate(roots):
            node = self.root_key(int(root))
            for level, (offsets, tokens) in enumerate(self.levels):
                lo, hi = offsets[node : node + 2]
                if level == step:
                    counts[row] = hi - lo
                    break
                token = int(prefixes[row, level])
                index = int(lo) + int(np.searchsorted(tokens[lo:hi], token))
                if index == hi or tokens[index] != token:
                    break
                node = index
        return counts
