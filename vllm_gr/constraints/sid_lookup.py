# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Warn about ``excluded_sids`` that the loaded catalog does not hold; they are ignored."""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any, ClassVar, cast

import numpy as np
from numpy.typing import NDArray

from vllm_gr.constraints.table import row_pair_keys
from vllm_gr.logger import init_logger

logger = init_logger(__name__)

_LOG_INTERVAL_S = 60.0


class AbsentSidLog:
    """Look a session's lists up in a host copy of the catalog and log what it lacks.

    A user's history often holds items that have left the catalog, so a worker logs at most
    one warning a minute, whatever the catalog version, and skips the lookup in between.
    """

    __slots__ = ("_keys", "_vocab_size")
    _next_log: ClassVar[float] = 0.0

    def __init__(self, keys: NDArray[np.int64], vocab_size: int) -> None:
        self._keys, self._vocab_size = keys, vocab_size

    @classmethod
    def build(
        cls, pair_keys: Any, child_offsets: Any, children: Any, *, vocab_size: int, trie_count: int
    ) -> AbsentSidLog | None:
        """Take the table's step-2 arrays; ``None`` if a SID's key would not fit int64."""
        if trie_count * vocab_size**3 - 1 > np.iinfo(np.int64).max:
            logger.warning(
                "excluded_sids: SIDs that are not in the catalog will be ignored without a "
                "warning, because %d catalogs of %d tokens are too large for the check",
                trie_count,
                vocab_size,
            )
            return None
        # One ascending key per catalog SID: pair_key * V + c.
        keys = np.repeat(pair_keys.astype(np.int64), np.diff(child_offsets))
        keys *= vocab_size
        keys += children
        return cls(keys, vocab_size)

    def absent(self, sids: Any, trie_id: int) -> NDArray[np.bool_]:
        """Which rows of ``[n, 3]`` ``sids`` the root's catalog does not hold."""
        vocab = self._vocab_size
        a, b, c = np.asarray(sids, dtype=np.int64).T
        keys = row_pair_keys(row_pair_keys(trie_id * vocab + a, b, vocab), c, vocab)
        found = np.minimum(np.searchsorted(self._keys, keys), self._keys.size - 1)
        return cast(NDArray[np.bool_], self._keys[found] != keys)

    def check(self, lists: Iterable[tuple[int, Any]]) -> None:
        """Warn if one session's ``(trie_id, excluded_sids)`` lists hold an absent SID."""
        now = time.monotonic()
        if now < AbsentSidLog._next_log:
            return
        listed = missing = 0
        example = None
        for trie_id, sids in lists:
            if sids is None:
                continue
            absent = self.absent(sids, trie_id)
            count = int(np.count_nonzero(absent))
            listed += len(sids)
            missing += count
            if count and example is None:
                example = (trie_id, tuple(sids[int(np.argmax(absent))].tolist()))
        if example is None:
            return
        logger.warning(
            "excluded_sids: ignored %d of the %d SIDs one batch listed, because their catalogs "
            "do not hold them; for example, trie_id=%d does not hold %s",
            missing,
            listed,
            *example,
        )
        AbsentSidLog._next_log = now + _LOG_INTERVAL_S


__all__ = ["AbsentSidLog"]
