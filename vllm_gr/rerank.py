# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Value-aware reranking of compact, three-token SID Beam results."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from vllm_gr.outputs import CompactBeamSearchOutput, CompactBeamSearchSequence


@dataclass(frozen=True, slots=True)
class RankedSID:
    """Original Beam candidate and its separate postprocessing scores."""

    sequence: CompactBeamSearchSequence
    business_score: float | None
    rank_score: float


def rerank_sids(
    output: CompactBeamSearchOutput,
    values: Mapping[tuple[int, int, int], float] | None,
    *,
    weight: float,
    top_k: int,
    begin_token_id: int | None = None,
    end_token_id: int | None = None,
) -> tuple[RankedSID, ...]:
    """Select up to top_k SIDs from one prompt's returned shortlist.

    Keys are complete semantic token ID triples without boundary markers.
    Supply the same boundary IDs used for generation. A missing key adds
    zero and has business_score=None. Ties preserve the original Beam order.
    With no table or zero weight, take the original prefix without lookups.
    """
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if isinstance(weight, bool) or not math.isfinite(weight):
        raise ValueError("weight must be finite")
    if values is None or weight == 0:
        return tuple(
            RankedSID(seq, None, seq.cumulative_logprob) for seq in output.sequences[:top_k]
        )

    start = int(begin_token_id is not None)
    size = start + 3 + int(end_token_id is not None)
    ranked = []
    for seq in output.sequences:
        ids = seq.token_ids
        if (
            len(ids) != size
            or (begin_token_id is not None and ids[0] != begin_token_id)
            or (end_token_id is not None and ids[-1] != end_token_id)
        ):
            raise ValueError("expected three SID tokens with the configured boundary markers")
        sid = (ids[start], ids[start + 1], ids[start + 2])
        value = values.get(sid)
        score = seq.cumulative_logprob
        if value is not None:
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"business score for SID {sid} must be finite")
            score += weight * value
        if not math.isfinite(score):
            raise ValueError(f"rank score for SID {sid} must be finite")
        ranked.append(RankedSID(seq, value, score))
    ranked.sort(key=lambda item: item.rank_score, reverse=True)
    return tuple(ranked[:top_k])
