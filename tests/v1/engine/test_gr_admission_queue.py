# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def,no-untyped-call,misc"
"""GR rejection through native EngineCore ADD queues, without a model/GPU."""

from collections import deque
from dataclasses import replace
from queue import Queue
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import msgspec
import numpy as np
import pytest
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequestType, FinishReason
from vllm.v1.engine.core import EngineCore, EngineCoreProc, EngineShutdownState
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from tests.helpers.beam_requests import make_batch_request, make_multi_batch_request
from tests.v1.engine.test_async_scheduling_scheduler import (
    packed_request,
    receipt,
    release_receipt,
)
from tests.v1.engine.test_async_scheduling_scheduler import (
    scheduler as _scheduler_fixture,
)
from vllm_gr.config.models import UserKVConfig
from vllm_gr.platforms.npu.user_kv import AscendUserKVGraphPolicy
from vllm_gr.user_kv import USER_KV_EXTRA_ARG, UserKVRef, history_token_digest
from vllm_gr.v1.beam.batch_contracts import (
    ADMISSION_REJECTED_CODE,
    BEAM_BATCH_PROTOCOL_VERSION,
    PREFILL_BUDGET_EXCEEDED_CODE,
    BeamBatchFailure,
    BeamBatchOutput,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
    GRAdmissionError,
)
from vllm_gr.v1.beam.dispatch import (
    GR_BATCH_RESULT_ATTR,
    GR_RETIRE_OUTPUT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GR_WORKER_RESULT_ATTR,
)
from vllm_gr.v1.core.sched.beam_async_scheduler import (
    consume_gr_retirement,
)
from vllm_gr.v1.core.sched.beam_session import GRResourceStatus, GRSessionStatus
from vllm_gr.v1.core.user_kv_cache import UserKVCache
from vllm_gr.v1.engine.core import _handle_submit_gr_session
from vllm_gr.v1.engine.engine_core_patch import (
    apply_engine_core_request_patches,
    make_patched_engine_init,
)

scheduler = _scheduler_fixture


def batch(name, *, prompt=7, n=3, client=3):
    result = make_batch_request(n)
    request = result.items[0].request
    request.request_id = name
    request.prompt_token_ids = np.full(prompt, 1, dtype=np.int64)
    request.client_index = client
    return msgspec.structs.replace(result, batch_id=name)


def bare_core(scheduler, cls):
    """Keep the actual preprocessing, dispatch, ADD and ERROR implementations."""
    core = object.__new__(cls)
    core.scheduler = scheduler
    core.vllm_config = scheduler.vllm_config
    core.batch_queue = deque(maxlen=2)
    core.batch_queue_size = 2
    core.mm_receiver_cache = None
    core.prefix_hash_config = None
    core.is_mm_encoder_only = False
    core._weight_version = "test"
    if not hasattr(kv_cache_utils, "NONE_HASH"):
        kv_cache_utils.init_none_hash(sha256)
    core.request_block_hasher = get_request_block_hasher(16, sha256)
    return core


@pytest.fixture
def core(scheduler):
    apply_engine_core_request_patches()
    core = bare_core(scheduler, EngineCoreProc)
    core.input_queue = Queue()
    core.output_queue = Queue()
    core.aborts_queue = Queue()
    core._deferred_inputs = deque()
    core.reject_new_requests = False
    core.engines_running = False
    core.shutdown_state = EngineShutdownState.RUNNING
    core.process_input_queue_block = False
    core._notify_idle_state_callbacks = lambda: None
    return core


def assert_one_error(core, name, client=3):
    target, output = core.output_queue.get_nowait()
    assert target == client
    assert output.finished_requests == [name]
    assert len(output.outputs) == 1
    assert output.outputs[0].request_id == name
    assert output.outputs[0].finish_reason is FinishReason.ERROR
    assert output.outputs[0].new_token_ids == []
    # A bare error output says only that something went wrong, so the frontend
    # can only report a server fault. The rejection is the request's answer and
    # has to travel as the terminal result the session never produced.
    rejection = output.outputs[0].kv_transfer_params["gr_batch_result"]
    assert rejection.batch_id == name
    assert rejection.output is None
    assert rejection.failure.code == ADMISSION_REJECTED_CODE
    assert rejection.failure.message.strip()
    assert core.output_queue.empty()


@pytest.mark.l1
def test_int32_overflow_in_second_member_rejects_whole_batch(core):
    request = make_multi_batch_request()
    request.items[1].request.prompt_token_ids = np.array([2**31], dtype=np.int64)
    core._handle_submit_gr_session(request)
    core._process_input_queue()

    assert_one_error(core, request.batch_id, client=0)
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})


@pytest.mark.l1
def test_public_pause_rejects_new_batch_without_registering_members(core):
    request = make_multi_batch_request()
    core.reject_new_requests = True
    core._handle_submit_gr_session(request)
    core._process_input_queue()

    client_index, outputs = core.output_queue.get_nowait()
    assert client_index == 0
    assert len(outputs.outputs) == 1
    output = outputs.outputs[0]
    assert output.request_id == request.batch_id
    assert output.error.code == "engine_paused" and output.error.retryable
    assert output.kv_transfer_params["gr_batch_result"].failure.code == "engine_paused"
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})


@pytest.mark.l1
def test_batch_rejects_active_limit_before_allocating(core):
    scheduler = core.scheduler
    scheduler.max_num_active_reqs = 1
    request = make_multi_batch_request()
    core._handle_submit_gr_session(request)
    core._process_input_queue()

    assert_one_error(core, request.batch_id, client=0)
    assert not scheduler.requests
    assert not getattr(scheduler, "_gr_v1_sessions", {})
    core._handle_submit_gr_session(batch("next"))
    core._process_input_queue()
    assert scheduler.schedule().num_scheduled_tokens == {"next": 7}


@pytest.mark.l1
def test_batch_waits_until_all_kv_blocks_and_watermark_fit(core):
    scheduler = core.scheduler
    manager = scheduler.kv_cache_manager
    request = make_multi_batch_request()
    for index, item in enumerate(request.items):
        item.request.prompt_token_ids = np.full(17, index, dtype=np.int64)
    manager.watermark_blocks = 1
    held = manager.block_pool.get_new_blocks(3)
    core._handle_submit_gr_session(request)
    core._process_input_queue()

    assert scheduler.schedule().num_scheduled_tokens == {}
    assert not scheduler.running
    assert not scheduler._gr_v1_sessions[request.batch_id].worker_resources_allocated

    manager.block_pool.free_blocks(held)
    assert scheduler.schedule().num_scheduled_tokens == {
        item.request.request_id: 17 for item in request.items
    }


@pytest.mark.l1
def test_batch_rejects_watermark_shortage_in_empty_pool(core):
    scheduler = core.scheduler
    request = make_multi_batch_request()
    for index, item in enumerate(request.items):
        item.request.prompt_token_ids = np.full(32, index, dtype=np.int64)
    scheduler.kv_cache_manager.watermark_blocks = 2
    core._handle_submit_gr_session(request)
    core._process_input_queue()

    assert_one_error(core, request.batch_id, client=0)
    assert not scheduler.requests
    assert not getattr(scheduler, "_gr_owner", None)


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [False, True], indirect=True)
def test_batch_rejects_cold_prefill_over_native_input_budget(core, scheduler):
    scheduler.max_num_scheduled_tokens = 96
    scheduler.scheduler_config.max_num_batched_tokens = 64
    request = make_multi_batch_request()
    for index, item in enumerate(request.items):
        item.request.prompt_token_ids = np.full(40, index, dtype=np.int64)
    free_blocks = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    core._handle_submit_gr_session(request)
    core._process_input_queue()

    if scheduler.kv_cache_manager.enable_caching:
        session = scheduler._gr_v1_sessions[request.batch_id]
        scheduled = scheduler.schedule()
        assert not scheduled.num_scheduled_tokens
        assert not session.worker_resources_allocated and session.issued_stages == 0
        result = scheduler.update_from_output(scheduled, ModelRunnerOutput(req_ids=[]))
        (output,) = result[0].outputs
        failure = output.kv_transfer_params["gr_batch_result"].failure
        assert failure.code == PREFILL_BUDGET_EXCEEDED_CODE
        assert "80 tokens with a scheduling budget of 64" in failure.message
    else:
        assert_one_error(core, request.batch_id, client=0)

    assert not scheduler.requests and not scheduler.running
    assert not getattr(scheduler, "_gr_owner", None)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_blocks


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
@pytest.mark.parametrize("evict", [False, True])
def test_warm_batch_rechecks_prefill_budget_before_first_stage(core, evict):
    scheduler = core.scheduler
    core._handle_submit_gr_session(batch("warm-cache", prompt=33, n=1))
    core._process_input_queue()
    complete(core, "warm-cache")

    request = make_multi_batch_request()
    for item in request.items:
        item.request.prompt_token_ids = np.full(33, 1, dtype=np.int64)
    core._handle_submit_gr_session(request)
    core._process_input_queue()
    if evict:
        assert scheduler.reset_prefix_cache()
    scheduled = scheduler.schedule()
    if not evict:
        assert scheduled.num_scheduled_tokens == {
            item.request.request_id: 1 for item in request.items
        }
        return

    assert scheduled.num_scheduled_tokens == {}
    result = scheduler.update_from_output(scheduled, ModelRunnerOutput(req_ids=[]))
    assert not scheduler.requests
    assert not scheduler._gr_v1_sessions
    assert scheduler._gr_owner is None
    (output,) = result[0].outputs
    assert output.request_id == request.batch_id
    assert output.kv_transfer_params["gr_batch_result"].failure.code == PREFILL_BUDGET_EXCEEDED_CODE


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("via_socket", [False, True])
def test_invalid_trie_rejected_before_native_add_and_engine_remains_usable(core, count, via_socket):
    core._gr_trie_count = core.scheduler._gr_trie_count = count
    bad = batch("bad-trie")
    bad = msgspec.structs.replace(
        bad, items=(msgspec.structs.replace(bad.items[0], trie_id=count),)
    )
    if via_socket:
        core._handle_submit_gr_session(bad)
        assert core.input_queue.empty()
    else:
        core._handle_client_request(EngineCoreRequestType.SUBMIT_GR_SESSION, bad)
    assert_one_error(core, "bad-trie")
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    good = batch("good-trie")
    good = msgspec.structs.replace(
        good, items=(msgspec.structs.replace(good.items[0], trie_id=count - 1),)
    )
    core._handle_submit_gr_session(good)
    core._process_input_queue()
    complete(core, "good-trie")


@pytest.mark.parametrize("via_socket", [False, True])
def test_negative_tokens_rejected_before_preprocessing(core, monkeypatch, via_socket):
    bad = batch("negative-token")
    bad.items[0].request.prompt_token_ids = np.array([-1, 2, 3], dtype=np.int64)
    preprocess = Mock(wraps=core.preprocess_add_request)
    monkeypatch.setattr(core, "preprocess_add_request", preprocess)
    free = core.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    if via_socket:
        core._handle_submit_gr_session(bad)
    else:
        core._handle_client_request(EngineCoreRequestType.SUBMIT_GR_SESSION, bad)
    assert core.input_queue.empty()
    preprocess.assert_not_called()
    assert_one_error(core, "negative-token")
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    assert core.scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free

    core._handle_submit_gr_session(batch("valid-after-negative"))
    core._process_input_queue()
    complete(core, "valid-after-negative")


@pytest.mark.parametrize("counts", [[1], [2, 2], [1, 2], [], [0]])
def test_engine_startup_publishes_live_trie_count(counts, monkeypatch):
    from vllm_gr.v1.engine.core import loaded_constraint_trie_count

    # This test isolates table-capacity publication after the startup gate.
    readiness_gate = Mock()
    monkeypatch.setattr(
        "vllm_gr.v1.engine.worker_readiness.verify_engine_backend_readiness", readiness_gate
    )
    engine = SimpleNamespace()

    def original(self):
        self.vllm_config = SimpleNamespace(
            additional_config={
                "vllm_gr": {"gr": {"beam_width": [4] * 3, "candidate_width": [4] * 3}}
            }
        )
        self.scheduler = SimpleNamespace()
        self.model_executor = SimpleNamespace(collective_rpc=Mock(return_value=counts))

    initialize = make_patched_engine_init(original)
    assert make_patched_engine_init(initialize) is initialize
    if not counts or len(set(counts)) != 1 or counts[0] < 1:
        with pytest.raises(RuntimeError, match="Trie count"):
            initialize(engine)
        assert not hasattr(engine, "_gr_trie_count")
    else:
        initialize(engine)
        assert engine._gr_trie_count == engine.scheduler._gr_trie_count == counts[0]
        engine.model_executor.collective_rpc.assert_called_once_with(loaded_constraint_trie_count)
    readiness_gate.assert_called_once_with(engine)


def test_worker_reports_loaded_table_not_configuration():
    from vllm_gr.v1.engine.core import loaded_constraint_trie_count

    runner = SimpleNamespace(constraint_backend=None)
    worker = SimpleNamespace(model_runner=runner)
    assert loaded_constraint_trie_count(worker) == 1
    runner.constraint_backend = SimpleNamespace(
        info=SimpleNamespace(table_metadata=SimpleNamespace(trie_count=3))
    )
    assert loaded_constraint_trie_count(worker) == 3


def worker_receipt(scheduler: Any, scheduled: Any) -> ModelRunnerOutput:
    """Build deterministic CPU stage, final-output and fallback retirement receipts."""
    if getattr(scheduled, GR_RETIRE_OUTPUT_ATTR, None) is not None:
        worker_output = release_receipt(scheduled)
    elif getattr(scheduled, GR_STAGE_OUTPUT_ATTR, None):
        worker_output = receipt(scheduled)
        results = {}
        for session_id, metadata in getattr(scheduled, GR_STAGE_OUTPUT_ATTR).items():
            if not metadata.is_last_stage:
                continue
            request = scheduler._gr_v1_sessions[session_id].request
            # CPU fixture for the terminal consumer contract. This tests
            # delivery/release, not model generation or the A5 adapter.
            sequences = tuple(
                BeamOutputSequence(
                    token_ids=(3,) * request.beam_params.max_tokens,
                    cumulative_logprob=-float(i),
                    parent_beam_indices=(0,) * request.beam_params.max_tokens,
                    finish_reason="length",
                    stop_token_id=None,
                )
                for i in range(request.output_options.num_return_sequences)
            )
            results[session_id] = BeamBatchResult(
                protocol_version=request.protocol_version,
                batch_id=session_id,
                output=BeamBatchOutput(
                    tuple(
                        BeamRequestOutput(item.item_index, item.request.request_id, sequences)
                        for item in request.items
                    )
                ),
                failure=None,
            )
        setattr(worker_output, GR_BATCH_RESULT_ATTR, results)
    else:
        ids = list(scheduled.num_scheduled_tokens)
        worker_output = ModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=[[3] for _ in ids],
        )
    return worker_output


def complete(core, name):
    """Drive the real Scheduler with deterministic Worker terminal receipts."""
    outputs: list[EngineCoreOutput] = []
    for _ in range(20):
        if not core.scheduler.has_requests():
            break
        scheduled = core.scheduler.schedule()
        worker_output = worker_receipt(core.scheduler, scheduled)
        result = core.scheduler.update_from_output(scheduled, worker_output)
        outputs.extend(out for group in result.values() for out in group.outputs)
    assert not core.scheduler.has_requests()
    assert name not in core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    assert getattr(core.scheduler, "_gr_owner", None) is None
    terminal = [out for out in outputs if out.request_id == name and out.finish_reason is not None]
    assert len(terminal) == 1
    assert terminal[0].finish_reason is not FinishReason.ERROR


@pytest.fixture
def user_directory(core):
    # Only the device capability report is synthetic. The core queue, native
    # AsyncScheduler, single-group KV manager and physical pool are real.
    scheduler = core.scheduler
    cache = UserKVCache(
        scheduler.kv_cache_manager,
        UserKVConfig(True, "host", 3, 4),
        16,
        AscendUserKVGraphPolicy(
            {(24, 1): 24, (24, 2): 32, (40, 2): 32, (56, 2): 32},
            frozenset({(1, 4), (2, 4)}),
        ),
    )
    scheduler._gr_user_kv_cache = cache
    return cache


def _set_user_history(request, uid, length, operation="reuse", version="v1"):
    tokens = np.full(length, 1 if uid == "a" else 2, dtype=np.int64)
    request.prompt_token_ids = tokens
    ref = UserKVRef(uid, version, 16, history_token_digest(tokens[:16]), operation)
    request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: ref.to_wire()}


def _user_pair(operation="reuse", name="session-0"):
    pair = make_multi_batch_request()
    pair.items[0].request.request_id = name
    pair.items[1].request.request_id = f"{name}:1"
    _set_user_history(pair.items[0].request, "a", 24, operation)
    _set_user_history(pair.items[1].request, "b", 32, operation)
    return msgspec.structs.replace(pair, batch_id=name)


def _submit(core, request):
    core._handle_submit_gr_session(request)
    core._process_input_queue()
    assert core.output_queue.empty()
    return core.scheduler._gr_v1_sessions[request.batch_id]


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
@pytest.mark.parametrize("fault", ["no-pages", "after-bind", "skip-second", "wrong-prefix"])
def test_user_kv_h06_rollback_and_handoff(core, user_directory, monkeypatch, fault):
    scheduler = core.scheduler
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    seed = batch("seed", prompt=24)
    _set_user_history(seed.items[0].request, "a", 24, "populate")
    _submit(core, seed)
    complete(core, seed.batch_id)
    (history,) = next(iter(user_directory._entries.values())).blocks
    initial_free = pool.get_num_free_blocks()
    assert history.ref_cnt == 1

    owner = _submit(core, _user_pair())
    next_owner = _submit(core, _user_pair(name="next"))
    first, second = owner.request_ids
    members = [scheduler.requests[r] for r in owner.request_ids]
    queues = scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting
    budget = scheduler.max_num_scheduled_tokens
    lookup = manager.get_computed_blocks
    allocate = manager.allocate_slots
    ready = scheduler._handle_blocked_waiting_request
    attempts = []

    def inject(request, count, **options):
        attempts.append((request.request_id, count, options["num_new_computed_tokens"]))
        assert options["delay_cache_blocks"] and options["num_lookahead_tokens"] == 2
        if request.request_id == second:
            # Observe real native state before the failure, not just the call order.
            assert not scheduler.running and options["has_scheduled_reqs"]
            assert manager.get_blocks(first).blocks[0][0] is history
            assert history.ref_cnt == 3 and pool.get_num_free_blocks() == initial_free - 1
            if fault == "no-pages":
                return None
        result = allocate(request, count, **options)
        assert result is not None
        if request.request_id == second and fault == "after-bind":
            raise RuntimeError("injected failure after binding the second row")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(manager, "allocate_slots", inject)
        if fault == "wrong-prefix":
            native_hit = scheduler._get_local_prefix_cache_hit

            def wrong_prefix(request, limit):
                blocks, tokens, boundary, diverged = native_hit(request, limit)
                if request.request_id == second:
                    # The count is still a miss. A stale page must not be adopted.
                    blocks = manager.create_kv_cache_blocks(([history],))
                return blocks, tokens, boundary, diverged

            patch.setattr(scheduler, "_get_local_prefix_cache_hit", wrong_prefix)
        if fault == "skip-second":
            patch.setattr(
                scheduler,
                "_handle_blocked_waiting_request",
                lambda request: request.request_id != second and ready(request),
            )
        step = scheduler.schedule()
        assert manager.allocate_slots is inject
    assert attempts == [(first, 8, 16), (second, 32, 0)]
    assert manager.get_computed_blocks == lookup
    assert scheduler.max_num_scheduled_tokens == budget
    assert all(
        a is b
        for a, b in zip(
            queues,
            (scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting),
            strict=True,
        )
    )
    assert not step.num_scheduled_tokens and not step.scheduled_new_reqs
    assert step.total_num_scheduled_tokens == 0 and not getattr(step, GR_STAGE_OUTPUT_ATTR)
    assert not owner.issued_stages and not owner.worker_resources_allocated
    assert not owner._kv_dispatch_leases and not owner._in_flight_dispatches
    assert all(not manager.get_blocks(r).blocks[0] for r in owner.request_ids)
    assert pool.get_num_free_blocks() == initial_free and history.ref_cnt == 1
    assert all(
        not r.num_in_flight_tokens and not r.num_output_placeholders and not r.num_computed_tokens
        for r in members
    )
    result = scheduler.update_from_output(step, ModelRunnerOutput(req_ids=[]))
    (output,) = result[0].outputs
    assert output.request_id == first and output.finish_reason is FinishReason.ERROR
    assert output.kv_transfer_params["gr_batch_result"].failure.code == "user_kv_admission"
    assert owner.resource_status is GRResourceStatus.CLOSED
    assert not scheduler.running and not scheduler.deferred_waiting
    assert not scheduler.kv_holding_waiting and not scheduler.async_kv_waiting
    assert [r.request_id for r in scheduler.waiting] == ["next", "next:1"]
    assert set(scheduler.requests) == set(scheduler._gr_v1_request_sessions) == {"next", "next:1"}
    assert scheduler._gr_owner is None
    assert not scheduler.update_from_output(step, ModelRunnerOutput(req_ids=[]))
    following = scheduler.schedule()
    assert following.num_scheduled_tokens == {"next": 8, "next:1": 32}
    assert following.gr_stage_metadata["next"].user_kv_cached_tokens == (16, 0)
    assert manager.get_blocks("next").blocks[0][0] is history
    assert scheduler._gr_owner == "next" and next_owner.owner_generation > owner.owner_generation
    scheduler.update_from_output(following, worker_receipt(scheduler, following))
    complete(core, "next")
    assert history.ref_cnt == 1 and pool.get_num_free_blocks() == initial_free


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
@pytest.mark.parametrize("fault", ["duplicate", "partial", "mixed", "digest", "b1-only"])
def test_user_kv_batch_rejection_before_first_add(core, user_directory, fault):
    request = _user_pair()
    second = request.items[1].request
    if fault == "duplicate":
        _set_user_history(second, "a", 32)
    elif fault == "partial":
        second.sampling_params.extra_args = None
    elif fault == "mixed":
        _set_user_history(second, "b", 32, "populate")
    elif fault == "digest":
        second.prompt_token_ids[0] += 1
    else:
        user_directory.graph_policy = AscendUserKVGraphPolicy({(56, 1): 56}, frozenset({(1, 4)}))
    core._handle_submit_gr_session(request)
    core._process_input_queue()
    assert_one_error(core, request.batch_id, client=0)
    assert not core.scheduler.requests and not core.scheduler.waiting
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
def test_user_kv_priority_preserves_logical_order_with_mixed_hits(core, user_directory):
    from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue

    scheduler = core.scheduler
    scheduler.scheduler_config.policy = "priority"
    scheduler.policy = SchedulingPolicy.PRIORITY
    for attr in ("waiting", "kv_holding_waiting", "async_kv_waiting"):
        setattr(scheduler, attr, create_request_queue(scheduler.policy))
    seed = batch("seed", prompt=24)
    _set_user_history(seed.items[0].request, "a", 24, "populate")
    _submit(core, seed)
    complete(core, seed.batch_id)
    request = _user_pair(name="z")
    request.items[1].request.request_id = "a"
    session = _submit(core, request)
    step = scheduler.schedule()
    assert [(row.req_id, row.num_computed_tokens) for row in step.scheduled_new_reqs] == [
        ("a", 0),
        ("z", 16),
    ]
    assert step.num_scheduled_tokens == {"a": 32, "z": 8}
    stage = step.gr_stage_metadata["z"]
    assert stage.request_ids == session.request_ids == ("z", "a")
    assert stage.user_kv_cached_tokens == (16, 0)
    assert stage.kv_blocks[0][0] == session.user_kv_by_request["z"].source.blocks[0].block_id
    scheduler.update_from_output(step, worker_receipt(scheduler, step))
    complete(core, "z")


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong-hit"])
def test_user_kv_invalid_native_rows_cancel_reservations(core, user_directory, monkeypatch, fault):
    from vllm_gr.v1.core.sched.beam_async_scheduler import _UserKVReservation

    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    initial = pool.get_num_free_blocks()
    owner = _submit(core, _user_pair())
    check = _UserKVReservation.check_output

    def corrupt(reservation, output):
        rows = output.scheduled_new_reqs
        if fault == "missing":
            rows.pop()
        elif fault == "duplicate":
            rows.append(rows[-1])
        else:
            rows[-1].num_computed_tokens += 16
        check(reservation, output)

    with monkeypatch.context() as patch:
        patch.setattr(_UserKVReservation, "check_output", corrupt)
        step = scheduler.schedule()
    assert not step.num_scheduled_tokens and not owner.issued_stages
    result = scheduler.update_from_output(step, worker_receipt(scheduler, step))
    (output,) = result[0].outputs
    assert output.kv_transfer_params["gr_batch_result"].failure.code == "user_kv_admission"
    assert pool.get_num_free_blocks() == initial
    assert not scheduler.requests and not scheduler._gr_v1_sessions


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
@pytest.mark.parametrize("failure_at", ["before", "queued", "registered"])
def test_user_kv_partial_add_rolls_back_only_this_batch(
    core, user_directory, monkeypatch, failure_at
):
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    initial = pool.get_num_free_blocks()
    request = _user_pair("populate")
    add = core.add_request

    def fail_second(native_request, wave):
        if native_request.gr_batch_member_index == 0:
            return add(native_request, wave)
        if failure_at == "registered":
            add(native_request, wave)
        elif failure_at == "queued":
            scheduler._enqueue_waiting_request(native_request)
        raise GRAdmissionError("injected second member failure")

    with monkeypatch.context() as patch:
        patch.setattr(core, "add_request", fail_second)
        core._handle_submit_gr_session(request)
        core._process_input_queue()
    assert_one_error(core, request.batch_id, client=0)
    assert not scheduler.requests and not scheduler.waiting and not scheduler.running
    assert not scheduler._gr_v1_sessions and not scheduler._gr_v1_request_sessions
    assert not scheduler.finished_req_ids and not scheduler.finished_req_ids_dict
    assert not user_directory._entries and pool.get_num_free_blocks() == initial
    _submit(core, request)
    complete(core, request.batch_id)


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
def test_user_kv_native_exception_releases_unconsumed_reservations(
    core, user_directory, monkeypatch
):
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    initial = pool.get_num_free_blocks()
    owner = _submit(core, _user_pair("populate"))
    ready = scheduler._handle_blocked_waiting_request

    def fail_second(request):
        if request.request_id == owner.request_ids[1]:
            assert all(
                scheduler.kv_cache_manager.get_blocks(rid).blocks[0] for rid in owner.request_ids
            )
            raise RuntimeError("native failure after reservation")
        return ready(request)

    with monkeypatch.context() as patch:
        patch.setattr(scheduler, "_handle_blocked_waiting_request", fail_second)
        with pytest.raises(RuntimeError, match="native failure after reservation"):
            scheduler.schedule()
    assert not scheduler.requests and not scheduler.running and not scheduler.waiting
    assert not scheduler._gr_v1_sessions and not scheduler._gr_v1_request_sessions
    assert not user_directory._entries and pool.get_num_free_blocks() == initial
    _submit(core, _user_pair(name="next"))
    complete(core, "next")


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
@pytest.mark.parametrize("in_flight", [False, True])
def test_user_kv_member_error_stops_siblings_and_drains(core, user_directory, in_flight):
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    initial = pool.get_num_free_blocks()
    owner = _submit(core, _user_pair("populate"))
    pending = [scheduler.schedule(), scheduler.schedule()] if in_flight else []
    finished = scheduler.finish_requests(owner.request_ids[1], RequestStatus.FINISHED_ERROR)
    assert {req.request_id for req in finished} == set(owner.request_ids)
    assert owner.status is GRSessionStatus.FAILED
    assert not scheduler.requests and not scheduler.running and not scheduler.waiting
    if pending:
        assert owner._kv_dispatch_leases and scheduler._gr_owner == owner.session_id
        assert not scheduler.schedule().num_scheduled_tokens
        for step in pending:
            scheduler.update_from_output(step, worker_receipt(scheduler, step))
        retire = scheduler.schedule()
        scheduler.update_from_output(retire, release_receipt(retire))
    assert not scheduler._gr_v1_sessions and not scheduler._gr_v1_request_sessions
    assert not owner._kv_dispatch_leases and not user_directory._entries
    assert pool.get_num_free_blocks() == initial
    _submit(core, _user_pair(name="next"))
    complete(core, "next")


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
@pytest.mark.parametrize("fault", ["missing", "swapped", "version", "invalid-token"])
def test_user_kv_validates_whole_terminal_before_publish(core, user_directory, fault):
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    initial = pool.get_num_free_blocks()
    session = _submit(core, _user_pair("populate"))
    for _ in range(2):
        step = scheduler.schedule()
        scheduler.update_from_output(step, worker_receipt(scheduler, step))
    states = list(session.user_kv_by_request.values())
    assert all(state.pending is not None for state in states)
    last = scheduler.schedule()
    out = worker_receipt(scheduler, last)
    results = getattr(out, GR_BATCH_RESULT_ATTR)
    valid = results[session.session_id]
    items = valid.output.items
    if fault == "missing":
        items = items[:1]
    elif fault == "swapped":
        items = items[::-1]
    elif fault == "invalid-token":
        seq = msgspec.structs.replace(items[1].sequences[0], token_ids=(-1,) * 3)
        items = (
            items[0],
            msgspec.structs.replace(items[1], sequences=(seq, *items[1].sequences[1:])),
        )
    results[session.session_id] = msgspec.structs.replace(
        valid,
        protocol_version=valid.protocol_version + int(fault == "version"),
        output=BeamBatchOutput(items),
    )
    result = scheduler.update_from_output(last, out)
    (terminal,) = result[0].outputs
    assert terminal.finish_reason == FinishReason.ERROR
    assert terminal.kv_transfer_params["gr_batch_result"].failure.code == "worker_protocol_error"
    assert all(state.pending is None for state in states)
    assert not user_directory._entries and not scheduler._gr_v1_sessions
    assert pool.get_num_free_blocks() == initial
    _submit(core, _user_pair(name="next"))
    complete(core, "next")


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
@pytest.mark.parametrize("budget", ["max_users", "max_blocks"])
def test_user_kv_rejects_impossible_populate_before_eviction(core, user_directory, budget):
    scheduler = core.scheduler
    setattr(user_directory, budget, 1)
    seed = batch("seed", prompt=24)
    _set_user_history(seed.items[0].request, "a", 24, "populate")
    _submit(core, seed)
    complete(core, "seed")
    before = list(user_directory._entries.items())
    initial = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    request = _user_pair("populate")
    core._handle_submit_gr_session(request)
    core._process_input_queue()
    assert_one_error(core, request.batch_id, client=0)
    assert not scheduler.requests and not scheduler._gr_v1_sessions
    assert list(user_directory._entries.items()) == before
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == initial
    _submit(core, _user_pair())
    step = scheduler.schedule()
    assert step.gr_stage_metadata[request.batch_id].user_kv_cached_tokens == (16, 0)
    scheduler.update_from_output(step, worker_receipt(scheduler, step))
    complete(core, request.batch_id)


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
def test_user_kv_abort_while_retiring_preserves_release_proof(core, user_directory):
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    initial = pool.get_num_free_blocks()
    session = _submit(core, _user_pair("populate"))
    first = scheduler.schedule()
    scheduler.update_from_output(first, receipt(first, finished=True, released=False))
    retire = scheduler.schedule()
    original = getattr(retire, GR_RETIRE_OUTPUT_ATTR)
    scheduler.abort_gr_session(session.session_id)
    assert session.resource_status is GRResourceStatus.RETIRING
    assert session.retirement == original
    assert not getattr(scheduler.schedule(), GR_RETIRE_OUTPUT_ATTR, None)
    assert scheduler._gr_retire_id == original.retire_id == 1
    assert scheduler._gr_owner == session.session_id
    scheduler.update_from_output(retire, release_receipt(retire))
    assert session.resource_status is GRResourceStatus.CLOSED
    assert not scheduler._gr_v1_sessions and not user_directory._entries
    assert pool.get_num_free_blocks() == initial
    _submit(core, _user_pair(name="next"))
    complete(core, "next")


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
def test_user_kv_batch_publish_reuse_and_replan(core, user_directory):
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    initial = pool.get_num_free_blocks()
    published = _submit(core, _user_pair("populate"))
    complete(core, published.session_id)
    assert pool.get_num_free_blocks() == initial - 2
    owner = _submit(core, _user_pair())
    held = pool.get_new_blocks(initial - 2)
    assert not scheduler.schedule().num_scheduled_tokens
    assert len(user_directory._entries) == 2
    pool.free_blocks(held)
    step = scheduler.schedule()
    metadata = getattr(step, GR_STAGE_OUTPUT_ATTR)[owner.session_id]
    assert metadata.user_kv_cached_tokens == (16, 16)
    assert step.num_scheduled_tokens == dict(zip(owner.request_ids, (8, 16), strict=True))
    for index, rid in enumerate(owner.request_ids):
        source = owner.user_kv_by_request[rid].source
        assert metadata.kv_blocks[index][0] == source.blocks[0].block_id
    scheduler.update_from_output(step, worker_receipt(scheduler, step))
    complete(core, owner.session_id)
    assert pool.get_num_free_blocks() == initial - 2
    assert scheduler.reset_prefix_cache()
    assert pool.get_num_free_blocks() == initial


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
def test_user_kv_batch_rechecks_queued_version(core, user_directory):
    scheduler = core.scheduler
    writer = _submit(core, _user_pair("populate", name="writer"))
    reader = _user_pair(name="reader")
    # Still valid at ADD: the writer has not published its version yet.
    request = reader.items[0].request
    request.prompt_token_ids[0] = 3
    request.sampling_params.extra_args[USER_KV_EXTRA_ARG]["history_digest"] = history_token_digest(
        request.prompt_token_ids[:16]
    )
    queued = _submit(core, reader)
    _submit(core, batch("next"))
    for _ in range(writer.max_decode_steps + 1):
        step = scheduler.schedule()
        scheduler.update_from_output(step, worker_receipt(scheduler, step))
    assert writer.resource_status is GRResourceStatus.CLOSED
    assert len(user_directory._entries) == 2
    rejected = scheduler.schedule()
    assert not queued.issued_stages and not rejected.num_scheduled_tokens
    result = scheduler.update_from_output(rejected, ModelRunnerOutput(req_ids=[]))
    (terminal,) = result[0].outputs
    assert terminal.request_id == "reader" and terminal.finish_reason is FinishReason.ERROR
    assert terminal.kv_transfer_params["gr_batch_result"].failure.code == "user_kv_admission"
    assert scheduler._gr_owner is None
    assert len(user_directory._entries) == 2
    assert all(entry.blocks[0].ref_cnt == 1 for entry in user_directory._entries.values())
    complete(core, "next")


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
def test_user_kv_batch_permanent_pressure_releases_unissued_owner(core, user_directory):
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    # Both fresh rows need 5 blocks in total. The native pool has 7 usable
    # blocks, and the second row must leave the configured watermark.
    scheduler.kv_cache_manager.watermark_blocks = 3
    owner = _submit(core, _user_pair("populate"))
    _submit(core, batch("next"))
    output = scheduler.schedule()
    assert not owner.issued_stages and output.total_num_scheduled_tokens == 0
    result = scheduler.update_from_output(output, ModelRunnerOutput(req_ids=[]))
    (terminal,) = result[0].outputs
    assert terminal.kv_transfer_params["gr_batch_result"].failure.code == ADMISSION_REJECTED_CODE
    assert pool.get_num_free_blocks() == free and scheduler._gr_owner is None
    complete(core, "next")


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
def test_user_kv_batch_second_stage_failure_releases_first_pin(core, user_directory, monkeypatch):
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    owner = _submit(core, _user_pair("populate"))
    _submit(core, batch("next"))
    first, second = owner.user_kv_by_request.values()
    stage = user_directory.stage

    def stale_second_row(state, rid, blocks):
        stage(state, rid, () if state is second else blocks)

    monkeypatch.setattr(user_directory, "stage", stale_second_row)
    prefill = scheduler.schedule()
    assert not scheduler.update_from_output(prefill, worker_receipt(scheduler, prefill))
    assert first.pending is not None and second.pending is None
    retire = scheduler.schedule()
    result = scheduler.update_from_output(retire, release_receipt(retire))
    (output,) = result[0].outputs
    assert output.finish_reason is FinishReason.ERROR
    assert first.pending is None and not user_directory._entries
    assert not owner._kv_dispatch_leases and pool.get_num_free_blocks() == free
    complete(core, "next")


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
@pytest.mark.parametrize("replace_old", [False, True])
@pytest.mark.parametrize("lookahead", [False, True])
def test_user_kv_batch_decode_rejection_drains_both_members(
    core, user_directory, replace_old, lookahead
):
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    initial = pool.get_num_free_blocks()
    update = _user_pair("populate")
    if replace_old:
        _submit(core, _user_pair("populate", name="seed"))
        complete(core, "seed")
        # Five new pages and one busy page only leave room for one old history.
        held = pool.get_new_blocks(1)
        for item in update.items:
            item.request.sampling_params.extra_args[USER_KV_EXTRA_ARG]["history_version"] = "v2"
    owner = _submit(core, update)
    _submit(core, _user_pair(name="next"))
    prefill = scheduler.schedule()
    scheduler.update_from_output(prefill, worker_receipt(scheduler, prefill))
    states = tuple(owner.user_kv_by_request.values())
    assert len(states) == 2 and all(s.pending is not None for s in states)
    staged = [block for state in states for block in state.pending.blocks]
    decode = scheduler.schedule()
    successor = scheduler.schedule() if lookahead else None
    assert len(owner._kv_dispatch_leases) == 1 + int(lookahead)
    response = receipt(decode, finished=True, released=False)
    rejection = BeamBatchResult(
        BEAM_BATCH_PROTOCOL_VERSION,
        owner.session_id,
        None,
        BeamBatchFailure("user_kv_replay_rejected", "injected Decode rejection", None),
    )
    reports = getattr(response, GR_WORKER_RESULT_ATTR)
    reports[owner.session_id] = replace(
        reports[owner.session_id],
        produced_token_count=0,
        device_state=None,
        terminal_result=rejection,
    )
    response.sampled_token_ids = [[], []]
    assert not scheduler.update_from_output(decode, response)
    assert all(s.pending is not None for s in states)
    if successor is not None:
        assert len(owner._kv_dispatch_leases) == 1 and owner.retirement is None
        drained = receipt(successor, finished=True, released=False)
        reports = getattr(drained, GR_WORKER_RESULT_ATTR)
        reports[owner.session_id] = replace(reports[owner.session_id], produced_token_count=0)
        drained.sampled_token_ids = [[], []]
        assert not scheduler.update_from_output(successor, drained)
    assert not owner._in_flight_dispatches and not owner._kv_dispatch_leases
    assert all(block.ref_cnt > 0 for block in staged)
    retire = scheduler.schedule()
    result = scheduler.update_from_output(retire, release_receipt(retire))
    (output,) = result[0].outputs
    assert output.kv_transfer_params["gr_batch_result"] == rejection
    assert owner.resource_status is GRResourceStatus.CLOSED and scheduler._gr_owner is None
    assert all(block.ref_cnt == 0 for block in staged)
    assert all(s.pending is None for s in states)
    if replace_old:
        pool.free_blocks(held)
        (survivor,) = user_directory._entries.values()
        assert (survivor.ref.uid, survivor.ref.history_version) == ("b", "v1")
    else:
        assert not user_directory._entries
    assert pool.get_num_free_blocks() == initial - int(replace_old)
    next_step = scheduler.schedule()
    expected = (0, 16) if replace_old else (0, 0)
    assert next_step.gr_stage_metadata["next"].user_kv_cached_tokens == expected
    scheduler.update_from_output(next_step, worker_receipt(scheduler, next_step))
    complete(core, "next")
    assert pool.get_num_free_blocks() == initial - int(replace_old)


@pytest.mark.parametrize("rejection", ["kv_capacity", "width", "budget"])
def test_rejected_queued_gr_add_returns_error_then_valid_request_completes(core, rejection):
    bad = batch("bad")
    if rejection == "kv_capacity":
        # Keep the model-length limit larger than the total physical KV pool.
        core.scheduler.kv_cache_manager.max_model_len = 256
        bad.items[0].request.prompt_token_ids = np.full(129, 1, dtype=np.int64)
    else:
        params = msgspec.structs.replace(
            bad.beam_params, **({"beam_width": 8} if rejection == "width" else {"max_tokens": 4})
        )
        bad = msgspec.structs.replace(bad, beam_params=params)
    free = core.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    core._handle_submit_gr_session(bad)
    # Invalid shared semantics fail during preprocessing; capacity/owner
    # admission still runs on the Core thread without leaving ghost sessions.
    assert core.input_queue.qsize() == (0 if rejection == "budget" else 1)
    if rejection != "budget":
        assert core.output_queue.empty()
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    core._process_input_queue()
    assert_one_error(core, "bad")
    assert core.is_running()
    assert not core.scheduler.requests
    assert not core.scheduler.waiting
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    assert getattr(core.scheduler, "_gr_owner_generation", 0) == 0
    assert getattr(core.scheduler, "_gr_execution_capacity", None) is None
    assert core.scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    core._handle_submit_gr_session(batch("good"))
    core._process_input_queue()
    complete(core, "good")
    assert core.output_queue.empty()
    assert core.scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free


@pytest.mark.parametrize("rejection", ["ordinary", "duplicate", "oversized_gr"])
def test_queued_rejection_preserves_existing_gr_owner_and_in_flight_work(core, rejection):
    core._handle_submit_gr_session(batch("active"))
    core._process_input_queue()
    scheduler = core.scheduler
    session = scheduler._gr_v1_sessions["active"]
    native = scheduler.requests["active"]
    first = scheduler.schedule()
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    generation = scheduler._gr_owner_generation
    pending = set(session._in_flight_dispatches)
    name = "active" if rejection == "duplicate" else "bad"
    rejected = batch(name, client=9, prompt=65 if rejection == "oversized_gr" else 7)
    if rejection == "ordinary":
        core.input_queue.put_nowait(
            (
                EngineCoreRequestType.ADD,
                core.preprocess_add_request(packed_request(rejected.items[0].request)),
            )
        )
    else:
        core._handle_submit_gr_session(rejected)
    core._process_input_queue()
    assert_one_error(core, name, client=9)
    assert scheduler._gr_v1_sessions == {"active": session}
    assert scheduler.requests["active"] is native
    assert scheduler._gr_owner == "active"
    assert scheduler._gr_owner_generation == generation
    assert session._in_flight_dispatches == pending
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    scheduler.update_from_output(first, receipt(first))
    complete(core, "active")
    assert session.resource_status is GRResourceStatus.CLOSED
    assert core.output_queue.empty()


def test_queued_gr_add_cannot_displace_existing_ordinary_request(core):
    existing = packed_request(batch("ordinary", n=1, client=2).items[0].request)
    core.input_queue.put_nowait((EngineCoreRequestType.ADD, core.preprocess_add_request(existing)))
    core._process_input_queue()
    native = core.scheduler.requests["ordinary"]
    core._handle_submit_gr_session(batch("bad"))
    core._process_input_queue()
    assert_one_error(core, "bad")
    assert core.scheduler.requests == {"ordinary": native}
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    complete(core, "ordinary")


def test_input_loop_consumes_valid_add_after_rejection_in_same_queue(core):
    core._handle_submit_gr_session(batch("bad", prompt=65))
    core._handle_submit_gr_session(batch("good"))
    core._process_input_queue()
    assert_one_error(core, "bad")
    assert core.input_queue.empty()
    assert set(core.scheduler.requests) == {"good"}
    complete(core, "good")


def test_public_abort_finishes_all_gr_batch_members(core):
    request = make_multi_batch_request()
    core.scheduler.scheduler_config.max_num_seqs = 2
    core.scheduler.scheduler_config.max_num_batched_tokens = 8
    core._handle_submit_gr_session(request)
    core._process_input_queue()

    assert set(core.scheduler.requests) == {"session-0", "session-0:1"}
    core.abort_requests([request.batch_id])

    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    assert not getattr(core.scheduler, "_gr_v1_request_sessions", {})


@pytest.mark.parametrize("selector", ["member", "generator", "all"])
@pytest.mark.parametrize("in_flight", [False, True])
def test_native_finish_returns_entire_gr_batch_and_drains_before_release(core, selector, in_flight):
    request = make_multi_batch_request()
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    initial_free = pool.get_num_free_blocks()
    core._handle_submit_gr_session(request)
    core._process_input_queue()
    members = dict(scheduler.requests)
    session = scheduler._gr_v1_sessions[request.batch_id]
    pending = [scheduler.schedule(), scheduler.schedule()] if in_flight else []
    request_ids = {
        "member": "session-0:1",
        "generator": (name for name in ("missing", "session-0:1", "session-0:1")),
        "all": None,
    }[selector]

    finished = scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)

    assert {item.request_id for item in finished} == set(members)
    assert len(finished) == 2
    assert all(isinstance(item, Request) and item is members[item.request_id] for item in finished)
    assert all(item.status is RequestStatus.FINISHED_ABORTED for item in finished)
    assert not scheduler.requests
    assert not scheduler.running
    assert not scheduler.waiting
    assert not scheduler.kv_holding_waiting
    assert not scheduler.async_kv_waiting
    assert not scheduler.deferred_waiting
    assert session.status is GRSessionStatus.ABORTED
    assert scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED) == []

    if in_flight:
        assert session.resource_status is GRResourceStatus.DRAINING
        assert pool.get_num_free_blocks() < initial_free
        for scheduled in pending:
            scheduler.update_from_output(scheduled, receipt(scheduled))
        assert not session._kv_dispatch_leases
        assert session.resource_status is GRResourceStatus.DRAINING
        retirement = scheduler.schedule()
        scheduler.update_from_output(retirement, release_receipt(retirement))
        # Duplicate completion must not free another generation's resources.
        assert consume_gr_retirement(scheduler, retirement, release_receipt(retirement)) is None
    assert session.resource_status is GRResourceStatus.CLOSED
    assert pool.get_num_free_blocks() == initial_free
    assert not scheduler._gr_v1_sessions
    assert not scheduler._gr_v1_request_sessions
    assert getattr(scheduler, "_gr_owner", None) is None


def test_native_abort_all_preserves_none_sentinel(core):
    finished = core.scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)

    assert finished == []


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
def test_native_add_failure_still_escapes_without_publishing_gr_state(
    core, monkeypatch, error_type
):
    failure = error_type("injected native insertion failure")

    def fail(request):
        raise failure

    # Failure after GR validation, exactly where native queue insertion runs.
    monkeypatch.setattr(core.scheduler, "_enqueue_waiting_request", fail)
    core._handle_submit_gr_session(batch("bad"))
    with pytest.raises(error_type) as raised:
        core._process_input_queue()
    assert raised.value is failure
    assert core.output_queue.empty()
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    assert getattr(core.scheduler, "_gr_owner_generation", 0) == 0
    assert getattr(core.scheduler, "_gr_execution_capacity", None) is None


def test_inprocess_admission_error_propagates_to_caller(scheduler):
    core = bare_core(scheduler, EngineCore)
    with pytest.raises(GRAdmissionError, match="total native KV capacity"):
        _handle_submit_gr_session(core, batch("bad", prompt=65))
    assert not scheduler.requests
    assert not getattr(scheduler, "_gr_v1_sessions", {})


def test_shutdown_add_keeps_native_abort_semantics(core):
    core.shutdown_state = EngineShutdownState.SHUTTING_DOWN
    core._handle_submit_gr_session(batch("stopping", prompt=65))
    core._process_input_queue()
    client, result = core.output_queue.get_nowait()
    assert client == 3
    assert result.outputs[0].request_id == "stopping"
    assert result.outputs[0].finish_reason is FinishReason.ABORT
    assert core.output_queue.empty()
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})


pytestmark = pytest.mark.cpu_test
