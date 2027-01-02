# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Native checkpoint collection and hook lifetimes without a GR scheduler."""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import KVCacheConfig

from tests.helpers.qwen35_kv import checkpointed_groups, qwen35_groups
from vllm_gr.config.models import UserKVConfig
from vllm_gr.user_kv import UserKVRef, history_token_digest
from vllm_gr.v1.core.native_kv_adapter import (
    CheckpointFault,
    CheckpointMismatch,
    NativeKVAdapter,
    get_num_hybrid_blocks_to_allocate,
    validate_checkpoint_dispatch,
)
from vllm_gr.v1.core.prefill_planner import PrefillPlan
from vllm_gr.v1.core.user_kv_cache import (
    CheckpointPlan,
    HistoryLayout,
    ReservedCheckpoints,
    UserKVCache,
    UserKVSessionState,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture
def adapter() -> NativeKVAdapter:
    groups = checkpointed_groups(qwen35_groups(), alignment=8)
    manager = KVCacheManager(
        kv_cache_config=KVCacheConfig(num_blocks=20, kv_cache_tensors=[], kv_cache_groups=groups),
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=True,
    )
    cache = UserKVCache(
        manager, UserKVConfig(True, "test", 2, 8), 16, Mock(), HistoryLayout(1, (0, 2), 8)
    )
    ref = UserKVRef("a", "v1", 30, history_token_digest(range(30)), "populate")
    state = UserKVSessionState(ref, ("test", None, "a"), saved_tokens=24)
    plan = PrefillPlan(
        "r",
        40,
        3,
        0,
        0,
        "cold",
        selection=cache.plan_prefill(state, 40),
        checkpoint_groups=cache.layout.state_group_ids,
    )
    owner = Mock(request_ids=("r",), user_kv=state)
    return NativeKVAdapter(manager, owner, cache, hybrid=True, plans={"r": plan})


def _reserve(adapter: NativeKVAdapter) -> UserKVSessionState:
    state, plan, cache = adapter.user_kv, adapter.user_plan, adapter.cache
    assert state is not None and plan is not None and cache is not None
    assert plan.selection is not None
    cache.commit_prefill(state, plan.selection, plan.request_id, plan.checkpoint_groups)
    assert isinstance(state.pins, ReservedCheckpoints)
    return state


def test_native_checkpoint_registration_contract(adapter: NativeKVAdapter) -> None:
    """Check the installed vLLM collector directly, before any adapter repair."""
    manager = adapter.manager
    first, _, last = manager.coordinator.single_type_managers
    state = _reserve(adapter)
    a, b = state.checkpoints
    assert a is not b and a.ref_cnt == b.ref_cnt == 2
    for group, block in ((first, a), (last, b)):
        assert set(group._pending_prefill_checkpoints) == {"r"}
        offset, registered = group._pending_prefill_checkpoints["r"]
        assert offset == 24 and registered is block
    exports, retained = manager.take_mamba_prefill_checkpoints()
    assert exports == {0: {"r": (24, a.block_id)}, 2: {"r": (24, b.block_id)}}
    assert len(retained) == 2 and {id(block) for block in retained} == {id(a), id(b)}
    assert not first._pending_prefill_checkpoints and not last._pending_prefill_checkpoints
    assert manager.take_mamba_prefill_checkpoints() == ({}, [])
    manager.block_pool.free_blocks(retained)
    assert adapter.cache is not None
    adapter.cache.release(state)
    assert a.ref_cnt == b.ref_cnt == 0


@pytest.mark.parametrize(
    "fault",
    [
        "missing-pin",
        "duplicate-pin",
        "foreign-pin",
        "same-id",
        "duplicate-registration",
        "missing-registration",
        "rollback",
        "undrained",
    ],
)
def test_native_checkpoint_pin_recovery(
    adapter: NativeKVAdapter, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    manager, cache = adapter.manager, adapter.cache
    assert cache is not None
    pool = manager.block_pool
    free = pool.get_num_free_blocks()
    (other,) = pool.get_new_blocks(1)
    state = _reserve(adapter)
    a, b = state.checkpoints
    first, _, last = manager.coordinator.single_type_managers
    if fault == "duplicate-registration":
        last._pending_prefill_checkpoints["r"] = (24, a)
    elif fault in ("missing-registration", "rollback"):
        del last._pending_prefill_checkpoints["r"]
        if fault == "rollback":
            pool.free_blocks([b])

    take = manager.take_mamba_prefill_checkpoints

    def faulty_take() -> tuple[dict[int, dict[str, tuple[int, int]]], list[KVCacheBlock]]:
        exports, retained = take()
        if fault == "missing-pin":
            retained.pop()
        elif fault == "duplicate-pin":
            retained[1] = retained[0]
        elif fault == "foreign-pin":
            retained[1] = other
        elif fault == "same-id":
            retained[1] = KVCacheBlock(b.block_id, ref_cnt=1)
        elif fault == "undrained":
            # Return a valid list but leave both entries for new_step_starts().
            first._pending_prefill_checkpoints["r"] = (24, a)
            last._pending_prefill_checkpoints["r"] = (24, b)
        return exports, retained

    monkeypatch.setattr(manager, "take_mamba_prefill_checkpoints", faulty_take)
    with adapter.allocation():
        exports, step_pins = manager.take_mamba_prefill_checkpoints()
    assert not exports and state.retention_error
    assert not first._pending_prefill_checkpoints and not last._pending_prefill_checkpoints
    assert not cache.publish(state)
    with pytest.raises(ValueError, match="committed request"):
        cache.stage(state, "r", ())
    # The step and session keep independent references until their own releases.
    assert a.ref_cnt == 2 and b.ref_cnt == (1 if fault == "rollback" else 2)
    pool.free_blocks(step_pins)
    first.new_step_starts()
    last.new_step_starts()
    assert a.ref_cnt == b.ref_cnt == other.ref_cnt == 1
    cache.release(state)
    cache.release(state)
    assert state.pins is None and not state.retention_error
    assert a.ref_cnt == b.ref_cnt == 0 and other.ref_cnt == 1
    pool.free_blocks([other])
    assert pool.get_num_free_blocks() == free and manager.reset_prefix_cache()


@pytest.mark.parametrize(
    "exports, reason, group",
    [
        pytest.param(None, CheckpointFault.GROUPS, None, id="absent"),
        pytest.param({0: {"r": (24, 5)}}, CheckpointFault.GROUPS, None, id="missing-group"),
        pytest.param(
            {0: {"r": (24, 5)}, 1: {"r": (24, 6)}}, CheckpointFault.GROUPS, None, id="wrong-group"
        ),
        pytest.param(
            {0: {"r": (24, 5)}, 2: {"r": (24, 6)}, 3: {}},
            CheckpointFault.GROUPS,
            None,
            id="extra-group",
        ),
        pytest.param(
            {False: {"r": (24, 5)}, 2: {"r": (24, 6)}},
            CheckpointFault.GROUPS,
            None,
            id="bool-group",
        ),
        pytest.param(
            {0: {"x": (24, 5)}, 2: {"r": (24, 6)}}, CheckpointFault.REQUEST, 0, id="wrong-request"
        ),
        pytest.param(
            {0: {"r": (24, 5), "x": (24, 7)}, 2: {"r": (24, 6)}},
            CheckpointFault.REQUEST,
            0,
            id="extra-request",
        ),
        pytest.param(
            {0: {"r": (24, 6)}, 2: {"r": (24, 5)}},
            CheckpointFault.DESTINATION,
            0,
            id="swapped-destinations",
        ),
        pytest.param(
            {0: {"r": (24, 5)}, 2: {"r": (24,)}}, CheckpointFault.TARGET, 2, id="malformed-target"
        ),
        pytest.param(
            {0: {"r": (24, 5)}, 2: {"r": (24.0, 6)}}, CheckpointFault.TARGET, 2, id="float-offset"
        ),
        pytest.param(
            {0: {"r": (24, 5)}, 2: {"r": (16, 6)}}, CheckpointFault.OFFSET, 2, id="wrong-offset"
        ),
    ],
)
def test_hybrid_user_kv_rejects_inconsistent_checkpoint_dispatch(
    exports: Any, reason: CheckpointFault, group: int | None
) -> None:
    ref = UserKVRef("a", "v1", 30, history_token_digest(range(30)), "populate")
    blocks = (KVCacheBlock(5, ref_cnt=1), KVCacheBlock(6, ref_cnt=1))
    plan = CheckpointPlan("export", "r", 24, ((0, 5), (2, 6)))
    state = UserKVSessionState(
        ref,
        ("test", None, "a"),
        saved_tokens=24,
        checkpoint_plan=plan,
        pins=ReservedCheckpoints(blocks),
    )
    assert validate_checkpoint_dispatch(exports, "r", state) == CheckpointMismatch(reason, group)
    assert state.checkpoints == blocks and all(block.ref_cnt == 1 for block in blocks)


@pytest.mark.parametrize("failure", ["estimate", "allocate", "collect"])
def test_hybrid_user_kv_restores_native_hooks_on_failure(
    adapter: NativeKVAdapter, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    manager = adapter.manager
    first, _, last = manager.coordinator.single_type_managers
    last.has_prefill_checkpoint_blocks = False

    def fail(*args: Any, **kwargs: Any) -> None:
        assert first.has_prefill_checkpoint_blocks == (failure == "collect")
        assert not last.has_prefill_checkpoint_blocks
        raise RuntimeError("native KV failure")

    if failure == "estimate":
        monkeypatch.setattr(manager.coordinator, "get_num_blocks_to_allocate", fail)
    elif failure == "allocate":
        monkeypatch.setattr(manager, "allocate_slots", fail)
    else:
        monkeypatch.setattr(manager, "take_mamba_prefill_checkpoints", fail)
    allocate = manager.allocate_slots
    lookup = manager.get_computed_blocks
    take = manager.take_mamba_prefill_checkpoints
    with pytest.raises(RuntimeError, match="native KV failure"), adapter.allocation():
        if failure == "estimate":
            get_num_hybrid_blocks_to_allocate(manager, "r", 40, 0, lookahead=3)
        elif failure == "allocate":
            request = Mock(request_id="r", num_prompt_tokens=40, num_computed_tokens=0)
            manager.allocate_slots(request, 40)
        else:
            manager.take_mamba_prefill_checkpoints()
    assert manager.allocate_slots == allocate
    assert manager.get_computed_blocks == lookup
    assert manager.take_mamba_prefill_checkpoints == take
    assert first.has_prefill_checkpoint_blocks
    assert not last.has_prefill_checkpoint_blocks
