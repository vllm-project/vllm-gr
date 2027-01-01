# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Exercise Beam admission at the capacity boundaries without a scheduler."""

from unittest.mock import Mock

import pytest
from vllm.v1.core.kv_cache_utils import KVCacheBlock

from vllm_gr.v1.core.prefill_admission import (
    PrefillDecision,
    decide_block_shortage,
    decide_oversized_hit,
    decide_prefill,
)
from vllm_gr.v1.core.prefill_planner import PrefillBatch, PrefillPlan
from vllm_gr.v1.core.user_kv_cache import UserKVSelection

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize(
    ("budget", "usable", "free", "running", "waiting", "expected"),
    [
        pytest.param(32, 5, 5, 0, 2, PrefillDecision.ADMIT, id="exact-fit"),
        pytest.param(31, 4, 0, 1, 2, PrefillDecision.REJECT_BUDGET, id="tokens-first"),
        pytest.param(32, 4, 4, 1, 2, PrefillDecision.REJECT_CAPACITY, id="permanent-watermark"),
        pytest.param(32, 5, 4, 1, 2, PrefillDecision.WAIT, id="slots-before-eviction"),
        pytest.param(32, 5, 4, 0, 2, PrefillDecision.NEED_BLOCKS, id="temporary-pressure"),
        pytest.param(32, 5, 5, 1, 1, PrefillDecision.ADMIT, id="one-already-running"),
        pytest.param(32, 5, 4, 2, 0, PrefillDecision.ADMIT, id="no-new-admission"),
    ],
)
def test_batch_capacity(
    budget: int, usable: int, free: int, running: int, waiting: int, expected: PrefillDecision
) -> None:
    batch = PrefillBatch(PrefillPlan(str(i), 16, 2, 0, 2, "cold") for i in range(2))
    assert (
        decide_prefill(
            batch,
            token_budget=budget,
            usable_blocks=usable,
            free_blocks=free,
            watermark=1,
            running=running,
            waiting=waiting,
            max_active=2,
        )
        is expected
    )


def test_recheck_live_pin_cost_after_eviction() -> None:
    page = KVCacheBlock(1, ref_cnt=1)
    batch = PrefillBatch([PrefillPlan("r", 32, 2, 16, 2, "hit", hit_blocks=((page,),))])

    def check(free: int, running: int = 0) -> PrefillDecision:
        return decide_prefill(
            batch,
            token_budget=16,
            usable_blocks=3,
            free_blocks=free,
            watermark=1,
            running=running,
            waiting=1,
            max_active=2,
        )

    assert check(2, running=1) is PrefillDecision.NEED_BLOCKS
    assert check(2) is PrefillDecision.ADMIT
    assert page.ref_cnt == 1
    page.ref_cnt = 0
    assert check(2) is PrefillDecision.NEED_BLOCKS
    assert check(3) is PrefillDecision.ADMIT
    assert page.ref_cnt == 0


@pytest.mark.parametrize(
    ("budget", "usable", "expected"),
    [
        (82, 8, PrefillDecision.RETRY_COLD),
        (81, 8, PrefillDecision.REJECT_CAPACITY),
        (82, 7, PrefillDecision.REJECT_CAPACITY),
    ],
)
def test_oversized_hit_checks_full_prompt_and_cold_extent(
    budget: int, usable: int, expected: PrefillDecision
) -> None:
    cold = PrefillPlan("r", 82, 2, 0, 8, "cold")
    assert decide_oversized_hit(cold, token_budget=budget, usable_blocks=usable) is expected


def test_oversized_hit_without_cold_plan() -> None:
    assert (
        decide_oversized_hit(None, token_budget=82, usable_blocks=12)
        is PrefillDecision.REJECT_CAPACITY
    )


@pytest.mark.parametrize(
    ("computed", "retried", "expected"),
    [
        (0, False, PrefillDecision.WAIT),
        (24, False, PrefillDecision.WAIT),
        (16, False, PrefillDecision.RETRY_COLD),
        (16, True, PrefillDecision.REJECT_RETRY),
        (0, True, PrefillDecision.REJECT_RETRY),
    ],
)
def test_shortage_after_eviction_or_native_allocation(
    computed: int, retried: bool, expected: PrefillDecision
) -> None:
    selection = UserKVSelection(0, Mock(tokens=24) if computed else None, computed, 0)
    assert decide_block_shortage(selection, retried=retried) is expected
