# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA launch geometry validation requires no accelerator or device tensors."""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("widths", "name"),
    [
        ((4.0, 4, 4), "beam_width"),
        ((4, 4.0, 4), "candidate_width"),
        ((4, 4, 4.0), "selection_width"),
    ],
)
def test_scratch_slots_rejects_non_int_widths(widths: tuple[Any, Any, Any], name: str) -> None:
    # Keep CUDA kernel imports out of collection; these calls never launch one.
    from vllm_gr.ops.cuda.beam_selection import beam_selection_scratch_slots

    with pytest.raises(TypeError, match=f"{name} must be an int"):
        beam_selection_scratch_slots(*widths)


def test_cuda_sort_capacity_boundary() -> None:
    from vllm_gr.ops.cuda.rec_constrained_topk import validate_cuda_sort_capacity

    validate_cuda_sort_capacity(65536, 65536, 65536)
    for values in ((65537, 1, 1), (1, 65537, 1), (1, 1, 65537)):
        with pytest.raises(ValueError, match="above supported 65536"):
            validate_cuda_sort_capacity(*values)
