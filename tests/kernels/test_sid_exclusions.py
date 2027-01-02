# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Host-side checks of the SID exclusion table and the step-2 launchers; the
kernels themselves run in ``test_sid_exclusions_gpu.py``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch

from tests.helpers.sid_lists import canonical_rows, exclusion_groups, random_rows
from vllm_gr.ops.cuda.sid_exclusions import (
    SID_TOKEN_BITS,
    SidExclusionTable,
    Step2Catalog,
    empty_step2_mask,
    mask_sid_exclusions_,
    rescore_sid_exclusions_,
    sid_key,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_TOKEN_MAX = (1 << SID_TOKEN_BITS) - 1
_CPU = torch.device("cpu")


@pytest.mark.parametrize("seed", range(6))
def test_build_groups_canonical_lists_in_order(seed: int) -> None:
    # Few distinct prefixes, so groups hold several SIDs and prompts share prefixes.
    # Prompt 0's (0, 0) group has key 0, a real group; prompt 2 reaches the token limit.
    first, third = (
        np.array(canonical_rows(np.vstack([random_rows(seed + p, 40, 3), extreme])), np.int32)
        for p, extreme in ((0, [0, 0, 5]), (1, [_TOKEN_MAX, _TOKEN_MAX, 0]))
    )
    lists = [first, None, third, np.zeros((0, 3), dtype=np.int32)]
    table = SidExclusionTable.build(lists, device=_CPU)
    assert table is not None
    groups, offsets, banned_c = exclusion_groups(lists)
    assert sid_key(2, _TOKEN_MAX, 1) == (2 << 42) | (_TOKEN_MAX << 21) | 1
    assert table.group_keys.dtype == torch.int64
    assert table.group_keys.tolist() == [sid_key(*group) for group in groups]
    assert table.group_offsets.dtype == table.banned_c.dtype == torch.int32
    assert table.group_offsets.tolist() == offsets
    assert table.banned_c.tolist() == banned_c
    assert table.max_group == max(np.diff(offsets))


def test_build_refuses_rows_admission_would_have_refused() -> None:
    # A token past its 21-bit field would alias another group.
    rows = np.array([[0, 0, 1 << SID_TOKEN_BITS]], dtype=np.int64)
    with pytest.raises(ValueError, match="must be canonical rows"):
        SidExclusionTable.build([rows], device=_CPU)


@pytest.mark.parametrize("excluded_sids", [[], [None, None], [None, np.zeros((0, 3), np.int32)]])
def test_build_returns_none_without_exclusions(excluded_sids: list[np.ndarray | None]) -> None:
    assert SidExclusionTable.build(excluded_sids, device=_CPU) is None


def _launch(launcher: str, rows: int = 2, **changes: Any) -> None:
    """Call a launcher with well-formed CPU inputs of ``rows`` rows, except ``changes``."""
    table = SidExclusionTable.build([np.array([[1, 2, 3]], np.int32)], device=_CPU)
    common: dict[str, Any] = {
        "table": table,
        "logits": torch.zeros(rows, 8),
        "temperatures": torch.ones(rows),
        "vocab_offset": 0,
    }
    if launcher == "mask":
        kwargs = {
            **common,
            "prefixes": torch.zeros((rows, 3), dtype=torch.int32),
            "row_prompts": torch.zeros(rows, dtype=torch.int32),
            "poison_non_finite": True,
            "out": empty_step2_mask(4, device=_CPU),
        }
        mask_sid_exclusions_(**{**kwargs, **changes})
    else:
        kwargs = {
            **common,
            "step2": empty_step2_mask(rows, device=_CPU),
            "token_ids": torch.zeros((rows, 3), dtype=torch.int32),
            "logprobs": torch.zeros(rows, 3),
            "valid_mask": torch.zeros((rows, 3), dtype=torch.bool),
            "valid_counts": torch.zeros(rows, dtype=torch.int32),
            "prefixes": torch.zeros((rows, 3), dtype=torch.int32),
            "catalog": Step2Catalog(
                torch.zeros(1, dtype=torch.int64),
                torch.zeros(2, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32),
                8,
                None,
            ),
        }
        rescore_sid_exclusions_(**{**kwargs, **changes})


_INT = torch.int32
_REFUSALS: list[tuple[str, str, Callable[[], Any], str]] = [
    # One case per kind of check: stride, dtype, device and shape.
    ("mask", "logits", lambda: torch.zeros(8, 2).t(), "unit-stride rows"),
    ("mask", "prefixes", lambda: torch.zeros((2, 3), dtype=torch.int64), "prefixes must be"),
    ("mask", "row_prompts", lambda: torch.zeros(2, dtype=_INT, device="meta"), "logits device"),
    ("rescore", "token_ids", lambda: torch.zeros((3, 3), dtype=_INT), "token_ids must be"),
]


@pytest.mark.parametrize(("launcher", "name", "value", "message"), _REFUSALS)
def test_launchers_refuse_malformed_inputs(
    launcher: str, name: str, value: Callable[[], Any], message: str
) -> None:
    """Each check runs on the host before any launch; the message names the input."""
    with pytest.raises(ValueError, match=message):
        _launch(launcher, **{name: value()})


@pytest.mark.parametrize("launcher", ["mask", "rescore"])
def test_launchers_skip_zero_rows(launcher: str) -> None:
    """A zero-row window launches nothing (a launch on CPU tensors would raise)."""
    _launch(launcher, rows=0, temperatures=torch.ones(1))
