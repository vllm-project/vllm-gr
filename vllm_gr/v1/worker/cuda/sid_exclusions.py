# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""One Beam session's ``excluded_sids`` at SID step 2: its table, row maps and mask buffers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch

from vllm_gr.ops.cuda.sid_exclusions import (
    SidExclusionTable,
    Step2Catalog,
    empty_step2_mask,
    mask_sid_exclusions_,
    no_step2_catalog,
    prewarm_sid_exclusions,
    rescore_sid_exclusions_,
)
from vllm_gr.v1.beam.batch_contracts import BeamBatchFailure, emptied_prompt_failure


class Step2Exclusions:
    """Mask and rescore one session's step-2 rows; the buffers are sized by the engine."""

    __slots__ = (
        "applied",
        "listed",
        "table",
        "_no_catalog",
        "_poison",
        "_rows_by_width",
        "_step2",
    )

    def __init__(
        self,
        excluded_sids: Sequence[np.ndarray | None],
        *,
        device: torch.device,
        widths: Iterable[int],
        max_rows: int,
        unconstrained: bool,
    ) -> None:
        """Upload the session's lists, at least one, on the current stream.

        ``unconstrained`` names the select op the session wraps: the table op turns a NaN or
        ``+inf`` logit into a NaN row, the unconstrained op drops it, and it never keeps a
        ``-inf`` pick, so its rescore needs no catalog.
        """
        table = SidExclusionTable.build(excluded_sids, device=device)
        assert table is not None, "the wire refuses an empty list"
        indices = torch.arange(len(excluded_sids), dtype=torch.int32, device=device)
        self.table, self._poison = table, not unconstrained
        self._no_catalog = no_step2_catalog(device) if unconstrained else None
        self.listed = tuple(prompt for prompt, sids in enumerate(excluded_sids) if sids is not None)
        self._rows_by_width = {width: indices.repeat_interleave(width) for width in widths}
        self._step2 = empty_step2_mask(max_rows, device=device)
        #: Set by ``rescore_``; the runner fails a session that ends its last stage without it.
        self.applied = False

    def mask_(
        self,
        logits: torch.Tensor,
        prefixes: torch.Tensor,
        temperatures: torch.Tensor,
        *,
        width: int,
        vocab_offset: int,
    ) -> None:
        """Hide each row's banned children in ``logits``, the window the select op reads."""
        mask_sid_exclusions_(
            self.table,
            logits,
            prefixes,
            self._rows_by_width[width],
            temperatures,
            vocab_offset=vocab_offset,
            poison_non_finite=self._poison,
            out=self._step2,
        )

    def rescore_(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        counts: torch.Tensor,
        *,
        vocab_offset: int,
        prefixes: torch.Tensor,
        catalog: Step2Catalog | None,
    ) -> None:
        """Clear banned picks and restore full-window scores; pass what ``mask_`` read and
        the select op's catalog (``None`` for the unconstrained op)."""
        if catalog is None:
            assert self._no_catalog is not None, "the table op needs its catalog"
            catalog = self._no_catalog
        token_ids, logprobs, valid_mask = candidates
        rescore_sid_exclusions_(
            self.table,
            self._step2,
            logits,
            token_ids=token_ids,
            logprobs=logprobs,
            valid_mask=valid_mask,
            valid_counts=counts,
            temperatures=temperatures,
            vocab_offset=vocab_offset,
            prefixes=prefixes,
            catalog=catalog,
        )
        self.applied = True

    def emptied_failure(self, counts: Sequence[int]) -> BeamBatchFailure | None:
        """Fail the request on the first listed prompt that ended without a beam."""
        prompt = next((prompt for prompt in self.listed if counts[prompt] == 0), None)
        return None if prompt is None else emptied_prompt_failure(prompt)


def prewarm_step2_exclusions(
    device: torch.device, model_config: Any, *, unconstrained: bool
) -> None:
    """Compile every kernel variant a session of this mode can launch before the first request."""
    dtype = model_config.dtype
    prewarm_sid_exclusions(
        device,
        logits_dtypes={dtype, getattr(model_config, "head_dtype", None) or dtype},
        poison_values=(not unconstrained,),
    )
