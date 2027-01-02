# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# pytest decorators are untyped in the mypy-only pre-commit environments.
# mypy: disable-error-code="misc,no-untyped-def,var-annotated,no-untyped-call"
import asyncio
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, replace
from types import MethodType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, call, patch

import msgspec
import numpy as np
import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.single_type_kv_cache_manager import (
    SingleTypeKVCacheManager,
)
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import Request

from tests.helpers.beam_requests import make_batch_request, make_multi_batch_request
from tests.helpers.gr_config import publish_test_limits, test_platform, worker_config
from tests.helpers.qwen35_kv import (
    checkpointed_groups,
    qwen35_groups,
    qwen35_layer_configs,
    qwen35_model_config,
)
from vllm_gr.config import GRConfig
from vllm_gr.config.models import UserKVConfig
from vllm_gr.config.parser import resolve_startup_config
from vllm_gr.platforms.npu.user_kv import AscendUserKVAdmissionPolicy
from vllm_gr.user_kv import USER_KV_EXTRA_ARG, UserKVRef, history_token_digest
from vllm_gr.v1.beam.admission import get_local_beam_limits
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchFailure,
    BeamBatchRequest,
    BeamBatchResult,
    GRAdmissionError,
)
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRDeviceStateRef,
    GRRetireResult,
    GRStageKind,
    GRWorkerResult,
)
from vllm_gr.v1.core.native_kv_adapter import guard_checkpoint_dispatch
from vllm_gr.v1.core.prefill_planner import PrefillBatch, PrefillPlanner
from vllm_gr.v1.core.sched.beam_async_scheduler import (
    _admit_owner,
    _gr_session_ready_to_finalize,
    _plan_first_prefill,
    _release_owner,
    abort_gr_session,
    add_gr_session,
    attach_gr_retirement,
    attach_gr_stage_metadata,
    can_issue_gr_stage,
    consume_gr_retirement,
    gr_admission,
    reset_gr_prefix_cache,
    update_gr_from_output,
)
from vllm_gr.v1.core.sched.beam_session import (
    GRResourceStatus,
    GRSessionState,
    GRSessionStatus,
)
from vllm_gr.v1.core.sched.gr_scheduler import (
    _GR_FINALIZING_IDS_ATTR,
    GRSchedulerMixin,
    _expand_gr_abort_request_ids,
    _finalize_ready_gr_session,
    _sync_gr_sessions_after_native_finish,
)
from vllm_gr.v1.core.user_kv_cache import (
    CheckpointPlan,
    ReservedCheckpoints,
    RetainedHistory,
    UserKVCache,
)
from vllm_gr.v1.engine.beam_session_client import (
    SyncGRSessionHandle,
    _terminal_result,
    abort_gr_session_async,
    abort_gr_session_sync,
    wait_gr_session_sync,
)
from vllm_gr.v1.engine.core import GREngineCore
from vllm_gr.v1.engine.core_client import (
    submit_gr_session_async as submit_gr_session_to_core_async,
)
from vllm_gr.v1.engine.core_client import (
    sync_mp_submit_gr_session,
)
from vllm_gr.v1.engine.user_kv_init import init_user_kv_cache
from vllm_gr.v1.engine.wire import register_engine_core_request_types


class _RequestStub:
    """Match native Request identity semantics used by the real queues."""

    request_id: str

    def __init__(self, **attributes: Any) -> None:
        self.__dict__.update(attributes)


def _scheduler() -> SimpleNamespace:
    native_request = _RequestStub(
        request_id="session-0",
        is_prefill_chunk=False,
        num_output_placeholders=0,
        num_prompt_tokens=3,
        num_computed_tokens=3,
    )
    return SimpleNamespace(
        block_size=16,
        cache_config=SimpleNamespace(block_size=16),
        scheduler_config=SimpleNamespace(async_scheduling=True, max_num_batched_tokens=4096),
        requests={"session-0": native_request},
        policy=SchedulingPolicy.FCFS,
        waiting=FCFSRequestQueue(),
        kv_holding_waiting=FCFSRequestQueue(),
        async_kv_waiting=FCFSRequestQueue(),
        running=[],
        pause_state=PauseState.UNPAUSED,
    )


def _scheduler_output() -> SimpleNamespace:
    return SimpleNamespace(num_scheduled_tokens={"session-0": 1})


def _add_scheduled_session(scheduler, request):
    session = add_gr_session(scheduler, request)
    assert _admit_owner(scheduler) is session
    return session


def _acknowledge_retirement(scheduler, session):
    retire = SimpleNamespace(total_num_scheduled_tokens=0, finished_req_ids=set())
    attach_gr_retirement(scheduler, retire)
    metadata = getattr(retire, GR_RETIRE_OUTPUT_ATTR)
    ack = GRRetireResult(metadata.session_id, metadata.owner_generation, metadata.retire_id, True)
    assert (
        consume_gr_retirement(scheduler, retire, SimpleNamespace(**{GR_RETIRE_RESULT_ATTR: ack}))
        is session
    )


def _hybrid_scheduler(
    *,
    moe: bool,
    device: str = "cuda",
    full_attention_group_id: int = 1,
    max_steps: int = 1,
    num_blocks: int = 4,
    batch_sizes: tuple[int, ...] = (1,),
    user_kv: bool = False,
    checkpoint_alignment: int = 8,
):
    gr, _, _ = resolve_startup_config(
        {"attention-config": {"backend": "CUSTOM"}},
        {
            "beam_batch_sizes": list(batch_sizes),
            "beam_width": [4],
            "candidate_width": [4],
            "max_decode_steps": max_steps,
            "constraint_mode": "none",
            "beam_graph_enabled": False,
            "prefill_graph_enabled": False,
            "worker_decision": True,
            **(
                {
                    "user_kv": {
                        "enabled": True,
                        "namespace": "test",
                        "max_users": 2,
                        "max_blocks": 8,
                    }
                }
                if user_kv
                else {}
            ),
        },
    )
    native = _scheduler()
    native.scheduler_config.disable_hybrid_kv_cache_manager = device == "npu"
    native.cache_config.enable_prefix_caching = user_kv
    native.cache_config.mamba_ssm_cache_dtype = "float32"
    config = worker_config(
        gr,
        SimpleNamespace(
            model_config=qwen35_model_config(moe=moe),
            device_config=SimpleNamespace(device_type=device),
            scheduler_config=native.scheduler_config,
            cache_config=native.cache_config,
            use_v2_model_runner=True,
        ),
    )
    platform = test_platform(device)
    if device == "npu":
        model = config.model_config
        model.hf_config = SimpleNamespace(model_type="qwen3_5", text_config=model.hf_text_config)
        config.parallel_config = SimpleNamespace(worker_cls=platform.get_gr_worker_cls())
        config.scheduler_config.max_num_seqs = 1
        config.cache_config.mamba_cache_dtype = "auto"
        config.cache_config.mamba_ssm_cache_dtype = "bfloat16"
        native.block_size = config.cache_config.block_size = 128
        # Ascend owns GDN state in the session. Only GQA enters the native pool.
        layers = {
            name: replace(layer, spec=replace(layer.spec, block_size=native.block_size))
            for name, layer in qwen35_layer_configs(model).items()
            if isinstance(layer.spec, AttentionSpec)
        }
        groups = [KVCacheGroup.from_layers(layers)]
    else:
        groups = qwen35_groups(config.model_config)
        if user_kv:
            groups = checkpointed_groups(groups, checkpoint_alignment)
        groups.insert(full_attention_group_id, groups.pop(1))
    config.additional_config["vllm_gr_limits"] = asdict(get_local_beam_limits(config, platform))

    class NativeScheduler(SimpleNamespace):
        def __init__(self, vllm_config):
            super().__init__(**vars(native))
            self.vllm_config = vllm_config
            self.max_num_active_reqs = getattr(self.scheduler_config, "max_num_seqs", 2)
            self.kv_cache_manager = KVCacheManager(
                kv_cache_config=KVCacheConfig(
                    num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
                ),
                max_model_len=256,
                scheduler_block_size=(
                    native.block_size if user_kv else max(group.block_size for group in groups)
                ),
                hash_block_size=native.block_size,
                enable_caching=user_kv,
            )

        def finish_requests(self, request_ids, finished_status):
            requests = [self.requests.pop(req_id) for req_id in request_ids]
            for request in requests:
                self.kv_cache_manager.free(request)
            return requests

    class HybridScheduler(GRSchedulerMixin, NativeScheduler):
        pass

    with patch("vllm_gr.platforms.get_current_gr_platform", return_value=platform):
        return HybridScheduler(config)


@pytest.mark.l1
def test_session_gdn_scheduler_matches_worker_with_reordered_layers():
    import torch
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_gr.platforms.npu.model_runner import AscendModelRunner

    scheduler = _hybrid_scheduler(moe=False, device="npu")
    config = scheduler.vllm_config
    limits = config.additional_config["vllm_gr_limits"]
    assert (limits["device_type"], limits["execution_mode"]) == ("npu", "prefill_only")
    assert limits["gdn_state_owner"] == "session" and limits["requires_fixed_prefill_widths"]
    mapping = scheduler.beam_kv_cache_mapping
    assert mapping.full_attention_group_id == 0 and mapping.full_attention_block_size == 128
    assert tuple(layer.layer_idx for layer in mapping.layers) == (3, 7, 11, 15, 19, 23)

    plan = scheduler.kv_cache_manager.kv_cache_config
    (group,) = plan.kv_cache_groups
    worker_group = replace(group, kv_cache_specs=dict(reversed(group.kv_cache_specs.items())))
    config.attention_config = SimpleNamespace(hisparse_config=None)
    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.LBNHC
    config.cache_config.prefix_cache_retention_interval = None
    worker_plan = get_kv_cache_config_from_groups(config, [worker_group], plan.num_blocks)
    context = {name: Mock() for name in worker_group.layer_names}
    config.compilation_config = SimpleNamespace(static_forward_context=context)
    runner = AscendModelRunner(config, torch.device("cpu"))
    with patch("vllm_gr.platforms.get_current_gr_platform", return_value=test_platform("npu")):
        runner.initialize_kv_cache(worker_plan)
    assert runner._gr_beam_kv_cache_mapping == mapping
    for name, layer in context.items():
        layer.bind_kv_cache.assert_called_once_with(runner.kv_cache.caches[name])


@pytest.mark.l1
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("beam_max_decode_steps", 2, "differs from the published limits"),
        ("beam_worker_decision", False, "worker_decision=True"),
        ("beam_candidate_width", 2, "beam_candidate_width"),
        ("enforce_eager", False, "enforce_eager=True"),
    ],
)
def test_session_gdn_rechecks_deployment_before_scheduler_registration(field, value, message):
    from vllm_gr.v1.beam.admission import verify_hybrid_beam_limits

    scheduler = _hybrid_scheduler(moe=False, device="npu")
    config = scheduler.vllm_config
    if field == "enforce_eager":
        config.model_config.enforce_eager = value
    else:
        gr = GRConfig.from_vllm_config(config)
        if field == "beam_candidate_width":
            gr = replace(
                gr, deployment=replace(gr.deployment, beam_width=None, candidate_width=None)
            )
        replace(gr, **{field: value}).write_to_vllm_config(config)
    with patch("vllm_gr.platforms.get_current_gr_platform", return_value=test_platform("npu")):
        with pytest.raises(ValueError, match=message):
            verify_hybrid_beam_limits(config)
        with patch(f"{__name__}.KVCacheManager") as manager:
            with pytest.raises(ValueError, match=message):
                type(scheduler)(config)
            manager.assert_not_called()


@pytest.mark.l1
@pytest.mark.parametrize(("invalid", "valid"), [(1e-50, 0.0), (1e40, 1.0)])
def test_session_gdn_checks_temperature_before_registration(invalid: float, valid: float):
    scheduler = _hybrid_scheduler(moe=False, device="npu")
    request = make_batch_request(1)
    replace = msgspec.structs.replace
    rejected = replace(request, beam_params=replace(request.beam_params, temperature=invalid))
    with pytest.raises(GRAdmissionError, match="temperature.*float32"):
        add_gr_session(scheduler, rejected)
    assert not getattr(scheduler, "_gr_v1_sessions", {})
    assert not getattr(scheduler, "_gr_v1_request_sessions", {})

    accepted = replace(request, beam_params=replace(request.beam_params, temperature=valid))
    assert add_gr_session(scheduler, accepted).request is accepted


@pytest.mark.l1
def test_session_gdn_checks_published_prefill_widths_before_registration():
    scheduler = _hybrid_scheduler(moe=False, device="npu")
    request = make_batch_request(1)
    replace = msgspec.structs.replace
    for params, returns in (
        (replace(request.beam_params, dynamic_beam_widths=(2,)), 2),
        (replace(request.beam_params, candidate_width=2), 4),
    ):
        invalid = replace(
            request,
            beam_params=params,
            output_options=replace(request.output_options, num_return_sequences=returns),
        )
        with pytest.raises(GRAdmissionError, match="fixed Beam"):
            add_gr_session(scheduler, invalid)
        assert not getattr(scheduler, "_gr_v1_sessions", {})
        assert not getattr(scheduler, "_gr_v1_request_sessions", {})

    assert add_gr_session(scheduler, request).request is request


@pytest.mark.l1
def test_session_gdn_checks_sid_capacity_before_registration():
    from dataclasses import replace

    from tests.helpers.gr_config import table_constraint
    from vllm_gr.config.models import ConstraintBackendKind, DeploymentOptions

    scheduler = _hybrid_scheduler(moe=False, device="npu", max_steps=3)
    config = scheduler.vllm_config
    widths, candidates = (4, 16, 8), (4, 4, 4)
    constraint = table_constraint(max_top_k=4)
    assert constraint.table is not None
    table = replace(constraint.table, backend=ConstraintBackendKind.PLATFORM)
    GRConfig(
        beam_max_decode_steps=3,
        beam_graph_enabled=False,
        constraint=replace(constraint, table=table),
        deployment=DeploymentOptions(
            beam_batch_sizes=(1,), beam_width=widths, candidate_width=candidates
        ),
    ).write_to_vllm_config(config)
    request = make_batch_request()
    update = msgspec.structs.replace
    params = update(request.beam_params, beam_width=16, dynamic_beam_widths=widths)
    invalid = update(params, per_parent_beam_widths=(4, 8, 4))
    with pytest.raises(GRAdmissionError, match="candidate_width=8 exceeds constraint_table"):
        add_gr_session(scheduler, update(request, beam_params=invalid))
    assert not scheduler._gr_v1_sessions and not getattr(scheduler, "_gr_v1_request_sessions", {})
    valid = update(request, beam_params=update(params, per_parent_beam_widths=candidates))
    assert add_gr_session(scheduler, valid).request is valid


@pytest.mark.l1
def test_session_gdn_checks_graph_plan_before_registration():
    from vllm_gr.config.models import DeploymentOptions

    scheduler = _hybrid_scheduler(moe=False, device="npu", max_steps=3, num_blocks=16)
    config = scheduler.vllm_config
    config.model_config.enforce_eager = False
    GRConfig(
        beam_max_decode_steps=3,
        beam_graph_enabled=True,
        deployment=DeploymentOptions(
            beam_batch_sizes=(1,),
            beam_width=(4, 4, 4),
            candidate_width=(4, 4, 4),
            prefill_token_buckets=(128,),
        ),
    ).write_to_vllm_config(config)
    request = make_batch_request(prompt_token_ids=[1] * 128)
    update = msgspec.structs.replace
    widths = update(request.beam_params, dynamic_beam_widths=(4, 2, 4))
    candidates = update(request.beam_params, per_parent_beam_widths=(4, 2, 2))
    for invalid, reason in (
        (make_batch_request(prompt_token_ids=[1] * 127), "exactly 128"),
        (make_batch_request(2, prompt_token_ids=[1] * 128), "generation stages"),
        (update(request, beam_params=widths), "captured Beam schedule"),
        (update(request, beam_params=candidates), "captured Beam schedule"),
    ):
        with pytest.raises(GRAdmissionError, match=reason):
            add_gr_session(scheduler, invalid)
        assert not scheduler._gr_v1_sessions
        assert not getattr(scheduler, "_gr_v1_request_sessions", {})
    assert add_gr_session(scheduler, request).request is request


@pytest.mark.l1
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_hybrid_prefill_rejects_unsupported_requests_before_registration(moe: bool):
    scheduler = _hybrid_scheduler(moe=moe)
    with pytest.raises(GRAdmissionError, match="batch size"):
        add_gr_session(scheduler, make_multi_batch_request(1))
    with pytest.raises(GRAdmissionError, match="Decode steps"):
        add_gr_session(scheduler, make_batch_request(2))
    request = make_batch_request(1)
    request.items[0].request.mm_features = [object()]
    with pytest.raises(GRAdmissionError, match="multimodal"):
        add_gr_session(scheduler, request)
    request = make_batch_request(1)
    request.items[0].request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: {}}
    with pytest.raises(GRAdmissionError, match="User KV"):
        add_gr_session(scheduler, request)
    # Two full-attention pages and two GDN groups cannot fit three usable pages.
    with pytest.raises(GRAdmissionError, match="total native KV capacity"):
        add_gr_session(scheduler, make_batch_request(1, prompt_token_ids=list(range(17))))
    scheduler.kv_cache_manager.enable_caching = True
    with pytest.raises(GRAdmissionError, match="prefix caching"):
        add_gr_session(scheduler, make_batch_request(1))
    assert not getattr(scheduler, "_gr_v1_sessions", {})


@pytest.mark.l1
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@pytest.mark.parametrize("full_attention_group_id", [0, 1, 2])
def test_hybrid_prefill_leases_all_groups_and_publishes_only_full_attention(
    moe: bool,
    full_attention_group_id: int,
):
    scheduler = _hybrid_scheduler(moe=moe, full_attention_group_id=full_attention_group_id)
    mapping = scheduler.beam_kv_cache_mapping
    assert mapping.full_attention_group_id == full_attention_group_id
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    native = scheduler.requests["session-0"]
    native.num_computed_tokens = 0
    session = _add_scheduled_session(scheduler, make_batch_request(1))
    busy = pool.get_new_blocks(1)
    assert _plan_first_prefill(scheduler, session, None) is None
    pool.free_blocks(busy)
    batch = _plan_first_prefill(scheduler, session, None)
    assert batch is not None and not batch.pins

    groups = manager.coordinator.allocate_new_blocks(native.request_id, 3, 3)
    blocks = [group[0] for group in groups]
    scheduler.running = [native]
    batch = _plan_first_prefill(scheduler, session, None)
    assert batch is not None and not batch.pins
    native.num_computed_tokens = 3
    scheduled = _scheduler_output()
    metadata = attach_gr_stage_metadata(scheduler, scheduled, session)
    assert scheduler.beam_kv_cache_mapping is mapping
    assert metadata.kv_blocks == ((blocks[full_attention_group_id].block_id,),)
    manager.free(native)
    session.status = GRSessionStatus.ABORTED
    assert all(block.ref_cnt == 1 for block in blocks)
    setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
    for _ in range(2):
        update_gr_from_output(scheduler, session, scheduled, SimpleNamespace())
        assert all(block.ref_cnt == 0 for block in blocks)
        assert pool.get_num_free_blocks() == 3


@pytest.mark.l1
def test_hybrid_batch_pins_distinct_native_groups_until_aborted_prefill_drains():
    request = make_multi_batch_request()
    scheduler = _hybrid_scheduler(moe=False, max_steps=3, num_blocks=7, batch_sizes=(1, 2))
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    # Both prompts need one full-attention page and two distinct GDN slots.
    for item in request.items:
        req = item.request
        scheduler.requests[req.request_id] = _RequestStub(
            request_id=req.request_id,
            is_prefill_chunk=False,
            num_output_placeholders=0,
            num_prompt_tokens=len(req.prompt_token_ids),
            num_computed_tokens=0,
        )
    session = _add_scheduled_session(scheduler, request)
    busy = pool.get_new_blocks(1)
    assert _plan_first_prefill(scheduler, session, None) is None
    pool.free_blocks(busy)
    batch = _plan_first_prefill(scheduler, session, None)
    assert batch is not None and not batch.pins

    blocks = []
    expected = []
    for req_id in reversed(session.request_ids):
        native = scheduler.requests[req_id]
        length = native.num_prompt_tokens
        groups = manager.coordinator.allocate_new_blocks(req_id, length + 2, length)
        blocks.extend(group[0] for group in groups)
        expected.append((groups[1][0].block_id,))
        native.num_computed_tokens = length
    assert len({b.block_id for b in blocks}) == 6
    output = SimpleNamespace(num_scheduled_tokens={"session-0:1": 2, "session-0": 3})
    stage = attach_gr_stage_metadata(scheduler, output, session)
    assert stage.kv_blocks == tuple(reversed(expected))
    abort_gr_session(scheduler, session.session_id)
    assert all(b.ref_cnt == 1 for b in blocks)
    setattr(output, GR_STAGE_OUTPUT_ATTR, {session.session_id: stage})
    update_gr_from_output(scheduler, session, output, SimpleNamespace())
    assert all(b.ref_cnt == 0 for b in blocks)
    assert pool.get_num_free_blocks() == 6


@pytest.mark.l1
def test_hybrid_decode_budgets_full_attention_lookahead_per_request():
    scheduler = _hybrid_scheduler(moe=False, max_steps=3)
    prompt = list(range(15))
    # The last output needs no KV slot. Only the third output crosses the page boundary.
    with pytest.raises(GRAdmissionError, match="total native KV capacity"):
        add_gr_session(scheduler, make_batch_request(3, prompt_token_ids=prompt))
    session = add_gr_session(scheduler, make_batch_request(2, prompt_token_ids=prompt))
    assert session.max_decode_steps == 1


@pytest.mark.l1
def test_hybrid_decode_reserves_lookahead_and_holds_all_groups_until_abort_drains():
    scheduler = _hybrid_scheduler(moe=True, max_steps=3, num_blocks=5)
    manager = scheduler.kv_cache_manager
    native = scheduler.requests["session-0"]
    scheduler.max_num_scheduled_tokens = 4096
    native.num_tokens = native.num_prompt_tokens = 15
    native.num_computed_tokens = native.num_in_flight_tokens = 0
    session = _add_scheduled_session(
        scheduler, make_batch_request(3, prompt_token_ids=list(range(15)))
    )
    busy = manager.block_pool.get_new_blocks(1)
    assert _plan_first_prefill(scheduler, session, None) is None
    manager.block_pool.free_blocks(busy)
    batch = _plan_first_prefill(scheduler, session, None)
    assert batch is not None and not batch.pins
    with gr_admission(scheduler):
        allocated = manager.allocate_slots(native, num_new_tokens=15, has_scheduled_reqs=False)
    assert [len(group) for group in allocated.blocks] == [1, 2, 1]
    native.num_computed_tokens = 15
    prefill = attach_gr_stage_metadata(scheduler, _scheduler_output(), session)
    assert prefill.kv_blocks == (tuple(block.block_id for block in allocated.blocks[1]),)
    native.num_computed_tokens += 1
    decode = attach_gr_stage_metadata(scheduler, _scheduler_output(), session)
    assert decode.input_device_state == prefill.output_device_state
    assert decode.kv_blocks == prefill.kv_blocks

    # Native abort drops its own reference, leaving both dispatch leases alive.
    blocks = [block for group in allocated.blocks for block in group]
    abort_gr_session(scheduler, session.session_id)
    assert all(block.ref_cnt == 2 for block in blocks)
    for stage, remaining in ((prefill, 1), (decode, 0)):
        receipt = GRWorkerResult(
            session.session_id,
            stage.dispatch_id,
            stage.stage_index,
            1,
            stage.output_device_state,
            False,
            owner_generation=stage.owner_generation,
        )
        scheduled = SimpleNamespace(**{GR_STAGE_OUTPUT_ATTR: {session.session_id: stage}})
        output = SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: receipt}})
        assert update_gr_from_output(scheduler, session, scheduled, output).error is None
        assert all(block.ref_cnt == remaining for block in blocks)
    assert manager.block_pool.get_num_free_blocks() == 4
    assert not scheduler.is_gr_session_retired(session.session_id)
    _acknowledge_retirement(scheduler, session)
    assert scheduler.is_gr_session_retired(session.session_id)


def _submit_hybrid_prefill(scheduler, operation, prompt, history, uid="a", max_tokens=3, **widths):
    batch = make_batch_request(max_tokens, prompt_token_ids=prompt)
    if widths:
        params = msgspec.structs.replace(batch.beam_params, **widths)
        batch = msgspec.structs.replace(batch, beam_params=params)
    request = batch.items[0].request
    ref = UserKVRef(uid, "v1", len(history), history_token_digest(history), operation)
    request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: ref.to_wire()}
    tokens = np.array(prompt, dtype=np.int32)
    native = Request.from_engine_core_request(
        msgspec.structs.replace(request, prompt_token_ids=tokens), None
    )
    native.gr_batch_request = batch
    scheduler.requests = {native.request_id: native}
    return add_gr_session(scheduler, batch), native


def _allocate_hybrid_prefill(scheduler, operation, prompt, history, **options):
    session, native = _submit_hybrid_prefill(scheduler, operation, prompt, history, **options)
    return session, native, _allocate_submitted_prefill(scheduler, session, native)


def _allocate_submitted_prefill(scheduler, session, native):
    manager = scheduler.kv_cache_manager
    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens > 0
        blocks, computed, _ = manager.get_computed_blocks(native, None)
        allocated = manager.allocate_slots(
            native,
            native.num_prompt_tokens - computed,
            new_computed_blocks=blocks,
            num_new_computed_tokens=computed,
        )
    assert allocated is not None
    native.num_computed_tokens = native.num_prompt_tokens
    scheduler.running = [native]
    session._dispatch_records[0] = Mock()  # Prefill was issued.
    return computed


def _finish_hybrid_request(scheduler, session, native):
    manager = scheduler.kv_cache_manager
    # Decode must neither grow native blocks nor retire the prompt states.
    before = manager.get_block_ids(native.request_id)
    with gr_admission(scheduler):
        assert manager.allocate_slots(native, 1) is manager.empty_kv_cache_blocks
    assert manager.get_block_ids(native.request_id) == before
    native.num_computed_tokens += 2
    manager.cache_blocks(native, native.num_computed_tokens)
    blocks = [block for group in manager.get_blocks(native.request_id).blocks for block in group]
    manager.free(native)
    assert all(block.block_hash is None for block in blocks)
    scheduler.requests.clear()
    scheduler.running.clear()
    _release_owner(scheduler, session)


@pytest.mark.l1
@pytest.mark.parametrize("full_attention_group_id", [0, 1, 2])
def test_hybrid_user_kv_saves_and_resumes_states_with_attention_pages(
    full_attention_group_id: int,
) -> None:
    scheduler, cache = _hybrid_user_kv(20, full_attention_group_id=full_attention_group_id)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    history = list(range(100, 130))
    prompt = [*history, *range(10)]
    state_groups = [i for i in range(3) if i != full_attention_group_id]

    session, native, computed = _allocate_hybrid_prefill(scheduler, "populate", prompt, history)
    assert computed == 0
    checkpoints, retained = manager.take_mamba_prefill_checkpoints()
    plan = session.user_kv.checkpoint_plan
    assert plan == CheckpointPlan(
        "export",
        native.request_id,
        24,
        tuple((group, checkpoints[group][native.request_id][1]) for group in state_groups),
    )
    # The last multiple of 8 inside 30 history tokens, halfway into the second page.
    assert {i: group[native.request_id][0] for i, group in checkpoints.items()} == dict.fromkeys(
        state_groups, 24
    )
    pool.free_blocks(retained)
    attention = manager.get_blocks(native.request_id).blocks[full_attention_group_id]
    cache.stage(session.user_kv, native.request_id, tuple(b.block_id for b in attention))
    assert session.user_kv.checkpoint_plan is plan and not session.user_kv.checkpoints
    assert cache.publish(session.user_kv)
    saved = {*(b.block_id for b in attention[:2]), *(b.block_id for b in retained)}
    _finish_hybrid_request(scheduler, session, native)
    assert pool.get_num_free_blocks() == 19 - len(saved)

    session, native, computed = _allocate_hybrid_prefill(
        scheduler, "reuse", [*history, *range(50, 75)], history
    )
    assert computed == 24
    copies, retained = manager.take_kv_cache_block_copies()
    # The request writes private copies, never the shared page or the saved states.
    assert {copy.src_block_id for copy in copies} == saved - {attention[0].block_id}
    assert not {copy.dst_block_id for copy in copies} & saved
    assert manager.take_mamba_prefill_checkpoints() == ({}, [])
    pool.free_blocks(retained)
    ids = manager.get_block_ids(native.request_id)
    assert all(len(ids[i]) == 4 and ids[i][-1] not in saved | {0} for i in state_groups)
    _finish_hybrid_request(scheduler, session, native)

    assert pool.get_num_free_blocks() == 19 - len(saved)
    assert cache.evict_idle()
    assert pool.get_num_free_blocks() == 19


@pytest.mark.l1
def test_hybrid_user_kv_releases_unpublished_states_and_skips_one_token_suffix() -> None:
    scheduler, cache = _hybrid_user_kv(20)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    history = list(range(24))

    session, native, _ = _allocate_hybrid_prefill(scheduler, "populate", [*history, 1, 2], history)
    pool.free_blocks(manager.take_mamba_prefill_checkpoints()[1])
    _finish_hybrid_request(scheduler, session, native)
    assert pool.get_num_free_blocks() == 19

    session, native, _ = _allocate_hybrid_prefill(scheduler, "populate", [*history, 1, 2], history)
    pool.free_blocks(manager.take_mamba_prefill_checkpoints()[1])
    attention = manager.get_block_ids(native.request_id)[1]
    cache.stage(session.user_kv, native.request_id, tuple(attention))
    assert cache.publish(session.user_kv)
    _finish_hybrid_request(scheduler, session, native)
    for suffix, expected in (([1], 0), ([1, 2], 24)):
        session, native, computed = _allocate_hybrid_prefill(
            scheduler, "reuse", [*history, *suffix], history
        )
        assert computed == expected
        pool.free_blocks(manager.take_kv_cache_block_copies()[1])
        _finish_hybrid_request(scheduler, session, native)

    with pytest.raises(GRAdmissionError, match="state checkpoint"):
        _allocate_hybrid_prefill(scheduler, "populate", list(range(7)), list(range(7)))


def _init_hybrid_user_kv(scheduler, *, max_blocks: int | None = None) -> None:
    engine = SimpleNamespace(
        scheduler=scheduler,
        model_executor=Mock(),
        vllm_config=SimpleNamespace(attention_config=SimpleNamespace(use_non_causal=False)),
    )
    config = GRConfig.from_vllm_config(scheduler.vllm_config)
    if max_blocks is not None:
        config = replace(config, user_kv=replace(config.user_kv, max_blocks=max_blocks))
    with patch("vllm_gr.platforms.get_current_gr_platform", return_value=test_platform("cuda")):
        init_user_kv_cache(engine, config)
    engine.model_executor.collective_rpc.assert_not_called()


def _hybrid_user_kv(
    num_blocks,
    *,
    max_blocks=8,
    max_model_len=256,
    checkpoint_alignment=8,
    full_attention_group_id=1,
):
    scheduler = _hybrid_scheduler(
        moe=False,
        max_steps=3,
        num_blocks=num_blocks,
        full_attention_group_id=full_attention_group_id,
        user_kv=True,
        checkpoint_alignment=checkpoint_alignment,
    )
    scheduler.max_num_scheduled_tokens = 4096
    scheduler.kv_cache_manager.max_model_len = max_model_len
    _init_hybrid_user_kv(scheduler, max_blocks=max_blocks)
    return scheduler, scheduler._gr_user_kv_cache


def _save_hybrid_history(scheduler, prompt, history, **options):
    session, native, _ = _allocate_hybrid_prefill(scheduler, "populate", prompt, history, **options)
    manager = scheduler.kv_cache_manager
    exports, retained = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(retained)
    attention = manager.get_block_ids(native.request_id)[1]
    cache = scheduler._gr_user_kv_cache
    cache.stage(session.user_kv, native.request_id, tuple(attention))
    assert cache.publish(session.user_kv)
    _finish_hybrid_request(scheduler, session, native)
    return len(exports)


@pytest.mark.l1
@pytest.mark.parametrize(
    "operation, cached", [("populate", True), ("reuse", True), ("reuse", False)]
)
def test_zero_export_action_rejects_writes(operation: str, cached: bool) -> None:
    scheduler, cache = _hybrid_user_kv(24)
    manager = scheduler.kv_cache_manager
    history = list(range(24))
    prompt = [*history, 1, 2]
    if cached:
        assert _save_hybrid_history(scheduler, prompt, history) == 2
    session, native, computed = _allocate_hybrid_prefill(scheduler, operation, prompt, history)
    state = session.user_kv
    if operation == "populate":
        assert state.checkpoint_plan == CheckpointPlan("retain", native.request_id, 24)
        assert computed == 0
    else:
        assert state.checkpoint_plan == CheckpointPlan("reuse", native.request_id, 0)
        assert computed == (24 if cached else 0)
    assert manager.take_mamba_prefill_checkpoints() == ({}, [])
    output = SchedulerOutput.make_empty()
    assert guard_checkpoint_dispatch(output, native.request_id, state) is None
    output.mamba_prefill_checkpoints = {0: {native.request_id: (24, 5)}}
    assert guard_checkpoint_dispatch(output, native.request_id, state) is not None
    assert output.mamba_prefill_checkpoints is None
    manager.block_pool.free_blocks(manager.take_kv_cache_block_copies()[1])
    _finish_hybrid_request(scheduler, session, native)
    assert state.checkpoint_plan is None
    assert cache.reset(manager.reset_prefix_cache)
    assert manager.block_pool.get_num_free_blocks() == 23


@pytest.mark.l1
def test_checkpoint_plan_binds_dispatch_and_staging_to_allocated_request() -> None:
    scheduler, cache = _hybrid_user_kv(20)
    manager = scheduler.kv_cache_manager
    history = list(range(24))
    session, native, _ = _allocate_hybrid_prefill(scheduler, "populate", [*history, 1], history)
    state = session.user_kv
    exports, retained = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(retained)
    output = SchedulerOutput.make_empty()
    output.mamba_prefill_checkpoints = {
        group: {"other": targets[native.request_id]} for group, targets in exports.items()
    }
    assert guard_checkpoint_dispatch(output, "other", state) is not None
    assert output.mamba_prefill_checkpoints is None
    pages = tuple(manager.get_block_ids(native.request_id)[1])
    with pytest.raises(ValueError, match="committed request"):
        cache.stage(state, "other", pages)
    state.pins = ReservedCheckpoints(state.checkpoints[::-1])
    with pytest.raises(ValueError, match="live history pages"):
        cache.stage(state, native.request_id, pages)
    assert state.pending is None
    _finish_hybrid_request(scheduler, session, native)
    assert manager.block_pool.get_num_free_blocks() == 19


@pytest.mark.l1
def test_hybrid_user_kv_reuses_a_fixed_history_with_dynamic_widths() -> None:
    scheduler, cache = _hybrid_user_kv(20)
    history = list(range(24))
    _save_hybrid_history(scheduler, [*history, 1], history)
    manager = scheduler.kv_cache_manager
    free = manager.block_pool.get_num_free_blocks()
    session, native, computed = _allocate_hybrid_prefill(
        scheduler,
        "reuse",
        [*history, 2, 3],
        history,
        dynamic_beam_widths=(4, 2, 4),
        per_parent_beam_widths=(4, 1, 2),
    )
    assert computed == len(history)
    manager.block_pool.free_blocks(manager.take_kv_cache_block_copies()[1])
    _finish_hybrid_request(scheduler, session, native)
    assert manager.block_pool.get_num_free_blocks() == free
    assert cache.evict_idle()


@pytest.mark.l1
def test_hybrid_user_kv_startup_requires_room_for_one_history() -> None:
    # States are saved every 8 tokens. One history takes 1 attention page and 2 states.
    with pytest.raises(ValueError, match="needs 3 blocks"):
        _hybrid_user_kv(20, max_blocks=2)
    with pytest.raises(ValueError, match="max_model_len >= 11, got 10"):
        _hybrid_user_kv(20, max_model_len=10)
    # Populate needs 1 page, 2 final states and 2 checkpoints. Reuse pins the
    # 3 history blocks and copies each one. The null block is not usable.
    for num_blocks in (5, 6):
        with pytest.raises(ValueError, match="needs 6 native KV blocks"):
            _hybrid_user_kv(num_blocks, max_blocks=3, max_model_len=11)


@pytest.mark.l1
@pytest.mark.parametrize("num_blocks", [10, 11], ids=["one-block-short", "fits"])
def test_hybrid_user_kv_startup_leaves_no_native_requests(num_blocks: int) -> None:
    # At 80 tokens the history pins five full pages and two states. Reuse
    # needs one more page and two final states. Populate also needs ten blocks.
    scheduler = _hybrid_scheduler(
        moe=False, user_kv=True, num_blocks=num_blocks, checkpoint_alignment=80
    )
    with (
        pytest.raises(ValueError, match="needs 10 native KV blocks")
        if num_blocks == 10
        else nullcontext()
    ):
        _init_hybrid_user_kv(scheduler)
    manager = scheduler.kv_cache_manager
    assert all(not group.req_to_blocks for group in manager.coordinator.single_type_managers)
    assert manager.block_pool.get_num_free_blocks() == num_blocks - 1


@pytest.mark.l1
def test_hybrid_user_kv_startup_cleans_up_after_estimator_failure() -> None:
    scheduler = _hybrid_scheduler(moe=False, user_kv=True, num_blocks=20)
    manager = scheduler.kv_cache_manager
    coordinator = manager.coordinator
    estimate = coordinator.get_num_blocks_to_allocate

    def fail_on_reuse(**kwargs):
        count = estimate(**kwargs)
        if kwargs["total_computed_tokens"]:
            raise RuntimeError("reuse probe failed")
        return count

    coordinator.get_num_blocks_to_allocate = fail_on_reuse
    with pytest.raises(RuntimeError, match="reuse probe failed"):
        _init_hybrid_user_kv(scheduler)
    assert all(not group.req_to_blocks for group in coordinator.single_type_managers)
    assert manager.block_pool.get_num_free_blocks() == 19
    assert not hasattr(scheduler, "_gr_user_kv_cache")


@pytest.mark.l1
@pytest.mark.parametrize("num_blocks", [7, 20])
def test_hybrid_user_kv_smallest_limits_save_and_reuse_a_history(num_blocks: int) -> None:
    scheduler, cache = _hybrid_user_kv(num_blocks, max_blocks=3, max_model_len=11)
    history = list(range(8))
    _save_hybrid_history(scheduler, [*history, 1], history, max_tokens=1)
    assert len(cache._entries) == 1
    _, _, computed = _allocate_hybrid_prefill(
        scheduler, "reuse", [*history, 1, 2], history, max_tokens=1
    )
    assert computed == 8


@pytest.mark.l1
@pytest.mark.parametrize("usable", [20, 21, 22, 23, 39])
def test_hybrid_user_kv_keeps_the_longest_checkpoint_of_one_history(usable: int) -> None:
    scheduler, cache = _hybrid_user_kv(usable + 1, max_blocks=10, checkpoint_alignment=64)
    pool = scheduler.kv_cache_manager.block_pool
    history = list(range(128))
    snapshots = []
    # Preserve the original 11 live + 2 export + 10 history block threshold.
    # Only a snapshot that survived normal allocation can suppress the export.
    keep = usable >= 23
    for prompt_length, saved_tokens, exports in (
        (128, 64, 2),
        (130, 128, 2),
        (128, 128 if keep else 64, 0 if keep else 2),
    ):
        assert _save_hybrid_history(scheduler, list(range(prompt_length)), history) == exports
        (saved,) = cache._entries.values()
        snapshots.append([block.block_id for block in saved.blocks])
        # One attention page per 16 tokens and 2 states. Everything else is free again.
        assert len(saved.blocks) == cache._resident_blocks == saved_tokens // 16 + 2
        assert all(block.ref_cnt == 1 for block in saved.blocks)
        assert pool.get_num_free_blocks() == usable - len(saved.blocks)

        session, native, computed = _allocate_hybrid_prefill(
            scheduler, "reuse", list(range(130)), history
        )
        assert computed == saved_tokens
        pool.free_blocks(scheduler.kv_cache_manager.take_kv_cache_block_copies()[1])
        _finish_hybrid_request(scheduler, session, native)
    assert (snapshots[2] == snapshots[1]) is keep
    assert cache.evict_idle() and pool.get_num_free_blocks() == usable


@pytest.mark.l1
def test_repeated_populate_rechecks_after_allocation_retry(monkeypatch) -> None:
    scheduler, cache = _hybrid_user_kv(24, max_blocks=10, checkpoint_alignment=64)
    manager = scheduler.kv_cache_manager
    history = list(range(128))
    _save_hybrid_history(scheduler, [*history, 1, 2], history)
    (saved,) = cache._entries.values()
    allocate = manager.allocate_slots
    attempts = []

    def retry(*args, **kwargs):
        attempts.append(kwargs["reserved_blocks"])
        if len(attempts) == 1:
            return None
        return allocate(*args, **kwargs)

    # Native allocation can still evict the candidate after admission succeeds.
    monkeypatch.setattr(manager, "allocate_slots", retry)
    assert _save_hybrid_history(scheduler, history, history) == 2
    assert attempts == [2, 2]
    (current,) = cache._entries.values()
    assert current is not saved and current.tokens == 64
    assert cache.evict_idle() and manager.block_pool.get_num_free_blocks() == 23


@pytest.mark.l1
@pytest.mark.parametrize("version, exports", [("v1", 0), ("v2", 2)])
def test_repeated_populate_checks_current_snapshot(monkeypatch, version, exports) -> None:
    scheduler, cache = _hybrid_user_kv(24, max_blocks=10, checkpoint_alignment=64)
    manager = scheduler.kv_cache_manager
    history = list(range(128))
    _save_hybrid_history(scheduler, [*history, 1, 2], history)
    ((key, saved),) = cache._entries.items()
    replacement = replace(saved, ref=replace(saved.ref, history_version=version))
    allocate = manager.allocate_slots

    def swap(*args, **kwargs):
        result = allocate(*args, **kwargs)
        cache._entries[key] = replacement
        return result

    monkeypatch.setattr(manager, "allocate_slots", swap)
    assert _save_hybrid_history(scheduler, history, history) == exports
    assert (cache._entries[key] is replacement) == (version == "v1")
    assert cache._entries[key].ref.history_version == "v1"
    assert cache.evict_idle() and manager.block_pool.get_num_free_blocks() == 23


@pytest.mark.l1
def test_repeated_populate_waits_for_busy_history() -> None:
    scheduler, cache = _hybrid_user_kv(24, max_blocks=10, checkpoint_alignment=64)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    history = list(range(128))
    _save_hybrid_history(scheduler, [*history, 1, 2], history)
    (saved,) = cache._entries.values()
    session, native = _submit_hybrid_prefill(scheduler, "populate", history, history)
    busy = pool.get_new_blocks(1)
    pool.touch(saved.blocks)
    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 0
    assert session.user_kv.checkpoint_plan is None
    assert session.user_kv.retained is None and not session.user_kv.checkpoints
    assert not session.terminal_result_pending
    pool.free_blocks(busy)
    pool.free_blocks(saved.blocks)
    assert _allocate_submitted_prefill(scheduler, session, native) == 0
    assert all(b.ref_cnt == 2 for b in saved.blocks)
    assert isinstance(session.user_kv.pins, RetainedHistory)
    assert session.user_kv.pins.history is saved and session.user_kv.pending is None
    assert session.user_kv.retained is saved
    assert session.user_kv.checkpoint_plan == CheckpointPlan("retain", native.request_id, 64)
    assert pool.get_num_free_blocks() == 2
    assert manager.take_mamba_prefill_checkpoints() == ({}, [])
    _finish_hybrid_request(scheduler, session, native)
    assert cache.evict_idle() and pool.get_num_free_blocks() == 23


@pytest.mark.l1
@pytest.mark.parametrize(
    "order, usable, expected, exports",
    [
        (("a", "b"), 21, [("b", 64), ("a", 64)], 2),
        (("a", "b"), 27, [("b", 64), ("a", 64)], 2),
        (("b", "a"), 21, [("a", 64)], 2),
        (("b", "a"), 23, [("a", 128)], 0),
        (("a", "b"), 29, [("b", 64), ("a", 128)], 0),
    ],
)
def test_repeated_populate_preserves_lru(order, usable, expected, exports) -> None:
    scheduler, cache = _hybrid_user_kv(usable + 1, max_blocks=16, checkpoint_alignment=64)
    histories = {"a": list(range(128)), "b": list(range(64))}
    for uid in order:
        history = histories[uid]
        assert _save_hybrid_history(scheduler, [*history, 1, 2], history, uid=uid) == 2

    # The original admission pass needs 13 blocks even if the export is skipped.
    assert _save_hybrid_history(scheduler, histories["a"], histories["a"]) == exports
    assert [(h.ref.uid, h.tokens) for h in cache._entries.values()] == expected
    pool = scheduler.kv_cache_manager.block_pool
    assert pool.get_num_free_blocks() == usable - cache._resident_blocks
    while cache.evict_idle():
        pass
    assert pool.get_num_free_blocks() == usable


@pytest.mark.l1
@pytest.mark.parametrize("other_history", [False, True])
def test_hybrid_user_kv_counts_each_state_checkpoint_once(other_history: bool) -> None:
    # 6 attention pages, 2 final states and 2 checkpoints. The other history holds 4 blocks.
    needed = 10 + 4 * other_history
    history = list(range(30))
    prompt = [*history, *range(100, 152)]
    scheduler, cache = _hybrid_user_kv(needed + 1)
    if other_history:
        _save_hybrid_history(scheduler, list(range(26)), list(range(24)), uid="b")
    _allocate_hybrid_prefill(scheduler, "populate", prompt, history)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 0
    assert len(cache._entries) == other_history
    # Native requests keep their own checkpoints.
    states = [scheduler.kv_cache_manager.coordinator.single_type_managers[i] for i in (0, 2)]
    assert all(group.has_prefill_checkpoint_blocks for group in states)

    if not other_history:
        scheduler, _ = _hybrid_user_kv(needed)
        session, _ = _submit_hybrid_prefill(scheduler, "populate", prompt, history)
        with gr_admission(scheduler):
            assert scheduler.max_num_scheduled_tokens == 0
        assert session.terminal_result_pending


@pytest.mark.l1
def test_hybrid_cache_guards_only_skip_beam_during_async_output_and_free() -> None:
    scheduler, _ = _hybrid_user_kv(20)
    manager = scheduler.kv_cache_manager
    manager.cache_blocks = cache_output = Mock()
    groups = manager.coordinator.single_type_managers
    on_free = [Mock() for _ in groups]
    for group, callback in zip(groups, on_free, strict=True):
        group.cache_blocks_on_free = callback

    session, native, _ = _allocate_hybrid_prefill(
        scheduler, "reuse", list(range(18)), list(range(16))
    )
    # Both calls happen after the temporary allocation hooks have been restored.
    _finish_hybrid_request(scheduler, session, native)
    ordinary = _RequestStub(request_id="ordinary", num_prompt_tokens=16)
    manager.cache_blocks(ordinary, 18)
    manager.free(ordinary)
    cache_output.assert_called_once_with(ordinary, 18)
    for callback in on_free:
        callback.assert_called_once_with(ordinary)


@pytest.mark.l1
@pytest.mark.parametrize(
    ("num_blocks", "outcome"), [(14, "hit"), (13, "cold")], ids=["hit-fits", "one-block-short"]
)
def test_hybrid_user_kv_runs_cold_when_only_the_hit_exceeds_capacity(
    num_blocks: int, outcome: str
) -> None:
    scheduler, cache = _hybrid_user_kv(num_blocks)
    pool = scheduler.kv_cache_manager.block_pool
    history = list(range(24))
    _save_hybrid_history(scheduler, [*history, 1, 2], history)
    prompt = [*history, *range(100, 158)]
    session, native = _submit_hybrid_prefill(scheduler, "reuse", prompt, history)
    if outcome == "hit":
        assert _allocate_submitted_prefill(scheduler, session, native) == 24
        assert pool.get_num_free_blocks() == 0
        assert len(cache._entries) == 1
        return
    (saved,) = cache._entries.values()
    with patch.object(cache, "_idle", wraps=cache._idle) as idle, gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 0
    idle.assert_called_once_with(saved)
    assert session.user_kv.retry_cold_prefill and not session.terminal_result_pending
    assert not cache._entries and pool.get_num_free_blocks() == num_blocks - 1
    assert _allocate_submitted_prefill(scheduler, session, native) == 0
    assert pool.get_num_free_blocks() == num_blocks - 1 - 8
    _finish_hybrid_request(scheduler, session, native)
    assert pool.get_num_free_blocks() == num_blocks - 1


@pytest.mark.l1
def test_user_kv_waits_for_active_slot_before_evicting_idle_history() -> None:
    scheduler, cache = _hybrid_user_kv(14)
    manager = scheduler.kv_cache_manager
    history = list(range(24))
    for uid in ("a", "b"):
        _save_hybrid_history(scheduler, [*history, 1, 2], history, uid=uid)
    saved = tuple(cache._entries.values())
    assert len(saved) == 2
    session, native = _submit_hybrid_prefill(scheduler, "reuse", list(range(80)), history)
    scheduler.max_num_active_reqs = 1
    scheduler.running = [SimpleNamespace(request_id="ordinary")]
    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 0
    assert tuple(cache._entries.values()) == saved
    assert not session.user_kv.retry_cold_prefill and not session.terminal_result_pending

    # Once the slot opens, only the unrelated history may be evicted.
    scheduler.running.clear()
    assert _allocate_submitted_prefill(scheduler, session, native) == 24
    (remaining,) = cache._entries.values()
    assert remaining is saved[0]
    manager.block_pool.free_blocks(manager.take_kv_cache_block_copies()[1])
    _finish_hybrid_request(scheduler, session, native)
    assert cache.evict_idle() and manager.block_pool.get_num_free_blocks() == 13


@pytest.mark.l1
def test_hybrid_user_kv_waits_for_capacity_and_reuses_planned_hit() -> None:
    scheduler, cache = _hybrid_user_kv(14)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    history = list(range(24))
    _save_hybrid_history(scheduler, [*history, 1, 2], history)
    (saved,) = cache._entries.values()
    session, native = _submit_hybrid_prefill(scheduler, "reuse", list(range(80)), history)

    # Four pins, three partial-block copies, four new pages including
    # Decode lookahead and two final states exactly fill the 13 usable blocks.
    busy = pool.get_new_blocks(1)
    with patch.object(cache, "_idle", wraps=cache._idle) as idle, gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 0
    idle.assert_not_called()
    assert not session.terminal_result_pending and not session.user_kv.retry_cold_prefill
    assert session.user_kv.epoch is None and session.user_kv.source is None
    assert session.user_kv.computed_tokens == 0
    assert all(block.ref_cnt == 1 for block in saved.blocks)
    pool.free_blocks(busy)

    coordinator = manager.coordinator
    estimate = Mock(wraps=coordinator.get_num_blocks_to_allocate)
    coordinator.get_num_blocks_to_allocate = estimate
    assert _allocate_submitted_prefill(scheduler, session, native) == 24
    admission, allocation = estimate.call_args_list
    assert admission.kwargs["new_computed_blocks"] is allocation.kwargs["new_computed_blocks"]
    for attempt in (admission, allocation):
        assert attempt.kwargs["num_tokens"] == 82
        assert attempt.kwargs["num_tokens_main_model"] == 80
    assert pool.get_num_free_blocks() == 0
    copies, retained = manager.take_kv_cache_block_copies()
    assert {copy.src_block_id for copy in copies} == {
        block.block_id for block in (saved.pages[-1], *saved.states)
    }
    pool.free_blocks(retained)
    _finish_hybrid_request(scheduler, session, native)
    assert all(block.ref_cnt == 1 for block in saved.blocks)
    assert cache.evict_idle() and pool.get_num_free_blocks() == 13


@pytest.mark.l1
@pytest.mark.parametrize("invalidate", ["replace", "reset"])
def test_hybrid_user_kv_replans_after_stale_lookup(invalidate: str) -> None:
    scheduler, cache = _hybrid_user_kv(20)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    history = list(range(24))
    prompt = [*history, 1, 2]
    if invalidate == "replace":
        _save_hybrid_history(scheduler, prompt, history)
    operation = "reuse" if invalidate == "replace" else "populate"
    session, native = _submit_hybrid_prefill(scheduler, operation, prompt, history)
    state = session.user_kv
    before = replace(state)
    allocate = Mock(wraps=manager.allocate_slots)
    manager.allocate_slots = allocate
    with gr_admission(scheduler):
        blocks, computed, _ = manager.get_computed_blocks(native)
        assert state == before
        if invalidate == "replace":
            # Equal contents and the same pins, but a different published snapshot.
            assert computed == 24
            cache._entries[state.key] = replace(cache._entries[state.key])
        else:
            assert computed == 0
            assert cache.reset(manager.reset_prefix_cache)
        assert (
            manager.allocate_slots(
                native,
                len(prompt) - computed,
                new_computed_blocks=blocks,
                num_new_computed_tokens=computed,
            )
            is None
        )
    allocate.assert_not_called()
    assert state == before
    assert not session.terminal_result_pending
    assert pool.get_num_free_blocks() == 19 - cache._resident_blocks
    assert _allocate_submitted_prefill(scheduler, session, native) == computed
    assert state.epoch == cache.epoch and state.computed_tokens == computed
    if invalidate == "replace":
        assert state.source is cache._entries[state.key]
        pool.free_blocks(manager.take_kv_cache_block_copies()[1])
    else:
        pool.free_blocks(manager.take_mamba_prefill_checkpoints()[1])
    _finish_hybrid_request(scheduler, session, native)
    assert cache.reset(manager.reset_prefix_cache)
    assert pool.get_num_free_blocks() == 19


@pytest.mark.l1
@pytest.mark.parametrize("outcome", ["failed", "raised", "replaced"])
def test_user_kv_commits_only_a_successful_current_allocation(monkeypatch, outcome: str) -> None:
    scheduler, cache = _hybrid_user_kv(20)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    history = list(range(24))
    prompt = [*history, 1, 2]
    _save_hybrid_history(scheduler, prompt, history)
    session, native = _submit_hybrid_prefill(scheduler, "reuse", prompt, history)
    state = session.user_kv
    before = replace(state)
    saved = cache._entries[state.key]
    allocate = manager.allocate_slots

    def attempt(*args, **kwargs):
        assert state == before
        if outcome == "failed":
            return None
        if outcome == "raised":
            raise RuntimeError("failed allocation")
        result = allocate(*args, **kwargs)
        assert result is not None
        cache._entries[state.key] = replace(saved)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(manager, "allocate_slots", attempt)
        error = (
            pytest.raises(RuntimeError, match="failed allocation")
            if outcome == "raised"
            else nullcontext()
        )
        with error, gr_admission(scheduler):
            blocks, computed, _ = manager.get_computed_blocks(native)
            assert computed == 24
            assert (
                manager.allocate_slots(
                    native, 2, new_computed_blocks=blocks, num_new_computed_tokens=computed
                )
                is None
            )
    assert state == before and not session.terminal_result_pending
    if outcome == "replaced":
        assert cache._entries[state.key] is not saved
    # Native copy endpoints are retained independently until step completion.
    pool.free_blocks(manager.take_kv_cache_block_copies()[1])
    assert all(block.ref_cnt == 1 for block in saved.blocks)
    assert pool.get_num_free_blocks() == 19 - cache._resident_blocks
    assert _allocate_submitted_prefill(scheduler, session, native) == 24
    assert state.source is cache._entries[state.key]
    assert state.epoch == cache.epoch and state.computed_tokens == 24
    pool.free_blocks(manager.take_kv_cache_block_copies()[1])
    _finish_hybrid_request(scheduler, session, native)
    assert cache.reset(manager.reset_prefix_cache)
    assert pool.get_num_free_blocks() == 19


@pytest.mark.l1
@pytest.mark.parametrize("reason", ["kv-capacity", "token-budget", "borrowed-history"])
def test_hybrid_user_kv_keeps_history_when_cold_prefill_cannot_run(reason: str) -> None:
    scheduler, cache = _hybrid_user_kv(13)
    history = list(range(24))
    _save_hybrid_history(scheduler, [*history, 1, 2], history)
    # 12 blocks are usable. A full Prefill needs 8 for 58 new tokens and 14 for 151.
    prompt = [*history, *range(100, 251 if reason == "kv-capacity" else 158)]
    if reason == "token-budget":
        scheduler.scheduler_config.max_num_batched_tokens = 81
    elif reason == "borrowed-history":
        (saved,) = cache._entries.values()
        scheduler.kv_cache_manager.block_pool.touch(saved.states)
    session, _ = _submit_hybrid_prefill(scheduler, "reuse", prompt, history)
    with patch.object(cache, "_idle", wraps=cache._idle) as idle, gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 0
    assert session.terminal_result_pending and not session.user_kv.retry_cold_prefill
    assert session._pending_terminal_result.failure.code == "admission_rejected"
    assert idle.call_count == (1 if reason == "borrowed-history" else 0)
    assert len(cache._entries) == 1


@pytest.mark.l1
def test_prefill_batch_counts_shared_and_held_pages_once() -> None:
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    shared, held = pool.get_new_blocks(2)
    cached = [shared, held]
    manager = SimpleNamespace(
        get_blocks=lambda _: KVCacheBlocks(([held],)),
        prefix_cache_lookup_enabled=lambda _: True,
        coordinator=SimpleNamespace(find_longest_cache_hit=lambda *_: ((cached,), 32, 0)),
    )
    planner = PrefillPlanner(cast(KVCacheManager, manager), 16, hybrid=False)
    request = SimpleNamespace(
        request_id="first",
        num_prompt_tokens=33,
        block_hashes=[],
        get_max_cache_hit_length=lambda: 32,
    )
    first = planner.for_request(cast(Request, request), 2, held=False, cache=None, selection=None)
    second = first._replace(request_id="second")
    running = planner.plan("running", 17, 2, computed_tokens=16, held=True)
    assert first.mode == "hit" and running.mode == "held"
    assert planner.plan("cold", 17, 2).mode == "cold"
    cached.clear()
    assert first.hit_blocks == ((shared, held),)
    batch = PrefillBatch([first, second, running])
    assert batch.query_tokens == 3 and batch.new_blocks == 3
    assert batch.pins == (shared, held) and batch.total_blocks == 5
    assert batch.required_free_blocks == 3
    pool.free_blocks([shared])
    # Pinning the shared free page now consumes one free slot for the whole batch.
    assert batch.required_free_blocks == 4 and batch.total_blocks == 5
    pool.free_blocks([held])


@pytest.mark.l1
def test_single_request_waits_for_transient_watermark_capacity() -> None:
    scheduler = _scheduler()
    owner = _add_scheduled_session(scheduler, make_batch_request())
    scheduler.requests["session-0"].num_prompt_tokens = 32 - owner.max_decode_steps
    scheduler.max_num_active_reqs = 2
    scheduler.running = [SimpleNamespace(request_id="ordinary")]
    scheduler.kv_cache_manager = SimpleNamespace(
        num_kv_cache_groups=1,
        block_pool=SimpleNamespace(num_gpu_blocks=3, get_num_free_blocks=lambda: 2),
        watermark_blocks=1,
        prefix_cache_lookup_enabled=lambda _: False,
    )
    assert _plan_first_prefill(scheduler, owner, None) is None
    scheduler.running.clear()
    batch = _plan_first_prefill(scheduler, owner, None)
    assert batch is not None and not batch.pins


@pytest.mark.l1
@pytest.mark.parametrize(
    ("queue", "free_blocks", "max_active", "watermark"),
    [("kv_holding_waiting", 1, 2, 1), ("running", 2, 1, 0), ("running", 1, 2, 1)],
)
def test_paused_new_drains_unissued_owner_with_native_kv(
    queue: str, free_blocks: int, max_active: int, watermark: int
) -> None:
    scheduler = _scheduler()
    owner = _add_scheduled_session(scheduler, make_batch_request())
    scheduler.pause_state = PauseState.PAUSED_NEW
    native = scheduler.requests["session-0"]
    native.num_prompt_tokens = 32 - owner.max_decode_steps
    native.num_computed_tokens = 16
    getattr(scheduler, queue).append(native)
    scheduler.max_num_active_reqs = max_active
    scheduler.max_num_scheduled_tokens = 32
    pool = BlockPool(num_gpu_blocks=free_blocks + 2, enable_caching=False, hash_block_size=16)
    held = pool.get_new_blocks(1)
    scheduler.kv_cache_manager = SimpleNamespace(
        num_kv_cache_groups=1,
        block_pool=pool,
        get_blocks=lambda _: KVCacheBlocks((held,)),
        watermark_blocks=watermark,
        prefix_cache_lookup_enabled=lambda _: False,
        allocate_slots=Mock(),
    )
    assert owner.issued_stages == 0
    reset_native = Mock(return_value=True)
    assert not reset_gr_prefix_cache(scheduler, reset_native, reset_running_requests=True)
    reset_native.assert_not_called()

    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 32


@pytest.mark.l1
def test_admission_restores_native_queues_and_prefix_cache_after_failure() -> None:
    scheduler = _scheduler()
    scheduler.max_num_active_reqs = 1
    scheduler.max_num_scheduled_tokens = 32
    scheduler.cache_config.block_size = scheduler.block_size = 8
    native = scheduler.requests["session-0"]
    native.num_prompt_tokens = native.num_tokens = 32
    native.num_computed_tokens = 0
    native.block_hashes = [b"known-block"]
    queues = {
        "waiting": scheduler.waiting,
        "kv_holding_waiting": scheduler.kv_holding_waiting,
        "async_kv_waiting": scheduler.async_kv_waiting,
    }
    scheduler.waiting.add_request(native)
    for name, queue in queues.items():
        ordinary = _RequestStub(request_id=name, is_finished=lambda: False)
        scheduler.requests[name] = ordinary
        queue.add_request(ordinary)
    initial_items = {name: list(queue) for name, queue in queues.items()}
    native.get_max_cache_hit_length = Mock(return_value=8)

    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=8)
    (hit,) = pool.get_new_blocks(1)
    pool.free_blocks((hit,))
    lookup = Mock(return_value=(([hit],), 8, 0))
    allocate = Mock()
    manager = SimpleNamespace(
        allocate_slots=allocate,
        block_pool=pool,
        coordinator=SimpleNamespace(find_longest_cache_hit=lookup),
        enable_caching=True,
        max_model_len=64,
        num_kv_cache_groups=1,
        prefix_cache_lookup_enabled=lambda _request: True,
        watermark_blocks=0,
    )
    scheduler.kv_cache_manager = manager
    add_gr_session(scheduler, make_batch_request())

    with pytest.raises(RuntimeError, match="native scheduling failed"), gr_admission(scheduler):
        assert list(scheduler.waiting) == [native]
        assert not scheduler.kv_holding_waiting
        assert not scheduler.async_kv_waiting
        assert all(getattr(scheduler, name) is queue for name, queue in queues.items())
        assert manager.allocate_slots is not allocate
        assert hit.ref_cnt == 1
        scheduler.max_num_scheduled_tokens = 0
        raise RuntimeError("native scheduling failed")

    lookup.assert_called_once_with(native.block_hashes, 8)
    assert all(getattr(scheduler, name) is queue for name, queue in queues.items())
    assert {name: list(queue) for name, queue in queues.items()} == initial_items
    assert scheduler.max_num_scheduled_tokens == 32
    assert manager.allocate_slots is allocate
    assert hit.ref_cnt == 0


@pytest.mark.parametrize(
    "call_style", ["default", "positional_false", "positional_true", "keyword_true"]
)
@pytest.mark.parametrize("raise_error", [False, True])
@pytest.mark.parametrize("delegates", [False, True])
def test_scheduler_mixin_processes_subclass_super_chain_once(
    monkeypatch, call_style, raise_error, delegates
) -> None:
    """The static GR mixin delegates once without changing native classes."""

    from vllm_gr.v1.core.sched import beam_async_scheduler as gr_async_scheduler

    native_calls: list[tuple[str, bool]] = []
    retirement_calls: list[object] = []

    class BaseScheduler:
        def __init__(self) -> None:
            coordinator = SimpleNamespace(cache_blocks=lambda *_args, **_kwargs: None)
            self.kv_cache_manager = SimpleNamespace(
                coordinator=coordinator,
                get_computed_blocks=lambda _request: (SimpleNamespace(blocks=()), 0),
                create_kv_cache_blocks=lambda blocks: SimpleNamespace(blocks=blocks),
            )
            self.cache_config = SimpleNamespace(block_size=16)
            self.requests = {}
            self.pause_state = PauseState.UNPAUSED

        def has_requests(self):
            return False

        def add_request(self, request):
            self.requests[request.request_id] = request

        def finish_requests(self, request_ids, finished_status):
            return None

        def reset_prefix_cache(self, *args, **kwargs):
            return True

        def update_from_output(self, *args, **kwargs):
            return {}

        def schedule(self, throttle_prefills=False):
            native_calls.append(("base", throttle_prefills))
            if raise_error:
                raise RuntimeError("native schedule failure")
            return SimpleNamespace(
                num_scheduled_tokens={},
                total_num_scheduled_tokens=0,
                finished_req_ids=set(),
            )

    monkeypatch.setattr(
        gr_async_scheduler,
        "attach_gr_retirement",
        lambda _scheduler, output: retirement_calls.append(output),
    )

    class BalanceScheduler(BaseScheduler):
        def schedule(self, throttle_prefills=False):
            native_calls.append(("balance", throttle_prefills))
            if delegates:
                return super().schedule(throttle_prefills)
            if raise_error:
                raise RuntimeError("native schedule failure")
            return SimpleNamespace(num_scheduled_tokens={})

    class GRBalanceScheduler(GRSchedulerMixin, BalanceScheduler):
        pass

    native_schedule = BaseScheduler.schedule
    platform_schedule = BalanceScheduler.schedule
    scheduler = GRBalanceScheduler()
    assert BaseScheduler.schedule is native_schedule
    assert BalanceScheduler.schedule is platform_schedule
    original_get_computed_blocks = scheduler.kv_cache_manager.get_computed_blocks
    original_cache_blocks = scheduler.kv_cache_manager.coordinator.cache_blocks
    expected_throttle = call_style in ("positional_true", "keyword_true")
    with (
        pytest.raises(RuntimeError, match="native schedule failure")
        if raise_error
        else nullcontext()
    ):
        if call_style == "default":
            output = scheduler.schedule()
        elif call_style == "keyword_true":
            output = scheduler.schedule(throttle_prefills=True)
        else:
            output = scheduler.schedule(expected_throttle)

    expected = [("balance", expected_throttle)]
    if delegates:
        expected.append(("base", expected_throttle))
    assert native_calls == expected
    if raise_error:
        assert retirement_calls == []
    else:
        assert retirement_calls == [output]
        assert output.gr_stage_metadata == {}
    assert not hasattr(scheduler, "_vllm_gr_schedule_patch_depth")
    assert scheduler.kv_cache_manager.get_computed_blocks is original_get_computed_blocks
    assert scheduler.kv_cache_manager.coordinator.cache_blocks is original_cache_blocks


def test_caller_formed_batch_is_one_ordered_scheduler_session() -> None:
    request = make_multi_batch_request()
    scheduler = _scheduler()
    scheduler.scheduler_config.max_num_seqs = 2
    scheduler.scheduler_config.max_num_batched_tokens = 8
    scheduler.requests["session-0:1"] = SimpleNamespace(
        request_id="session-0:1",
        is_prefill_chunk=False,
        num_prompt_tokens=2,
        num_computed_tokens=2,
    )

    session = _add_scheduled_session(scheduler, request)
    output = SimpleNamespace(num_scheduled_tokens={"session-0": 3, "session-0:1": 2})
    metadata = attach_gr_stage_metadata(scheduler, output, session)

    assert session.session_id == "session-0"
    assert session.request_ids == ("session-0", "session-0:1")
    assert session.batch_size == 2
    assert metadata is not None
    assert metadata.request_ids == session.request_ids
    assert metadata.num_prompt_tokens == 5
    assert metadata.num_prompt_tokens_by_request == (3, 2)


@pytest.mark.l1
@pytest.mark.parametrize(
    ("policy", "expected_order"),
    [
        ("fcfs", ["older-low", "later-high", "earlier-high"]),
        ("priority", ["earlier-high", "later-high", "older-low"]),
    ],
)
def test_waiting_sessions_follow_scheduler_policy(policy: str, expected_order: list[str]) -> None:
    scheduler = _scheduler()
    scheduler.scheduler_config.policy = policy

    def enqueue(batch_id: str, priority: int, arrival_time: float):
        batch = make_batch_request()
        item = batch.items[0]
        native = msgspec.structs.replace(
            item.request,
            request_id=batch_id,
            external_req_id=batch_id,
            priority=priority,
            arrival_time=arrival_time,
        )
        new_batch = msgspec.structs.replace(
            batch, batch_id=batch_id, items=(msgspec.structs.replace(item, request=native),)
        )
        return add_gr_session(scheduler, new_batch)

    active = enqueue("active", 0, 1.0)
    native = scheduler.requests.pop("session-0")
    native.request_id = "active"
    scheduler.requests["active"] = native
    assert _admit_owner(scheduler) is active
    assert attach_gr_stage_metadata(
        scheduler, SimpleNamespace(num_scheduled_tokens={"active": 3}), active
    )
    waiting = (
        enqueue("older-low", 10, 2.0),
        enqueue("later-high", -10, 4.0),
        enqueue("earlier-high", -10, 3.0),
    )
    assert _admit_owner(scheduler) is active
    assert all(session.resource_status is GRResourceStatus.WAITING for session in waiting)
    _release_owner(scheduler, active)

    for expected in expected_order:
        owner = _admit_owner(scheduler)
        assert owner is not None
        assert owner.session_id == expected
        _release_owner(scheduler, owner)
    assert _admit_owner(scheduler) is None


@pytest.mark.parametrize("native_block_ids", [False, True])
def test_caller_formed_batch_publishes_kv_blocks_in_member_order(
    native_block_ids: bool,
) -> None:
    scheduler = _scheduler()
    scheduler.scheduler_config.max_num_seqs = 2
    scheduler.scheduler_config.max_num_batched_tokens = 8
    scheduler.requests["session-0:1"] = SimpleNamespace(
        request_id="session-0:1",
        is_prefill_chunk=False,
        num_prompt_tokens=2,
        num_computed_tokens=2,
    )
    blocks = {
        "session-0": (SimpleNamespace(block_id=11), SimpleNamespace(block_id=12)),
        "session-0:1": (SimpleNamespace(block_id=21),),
    }
    touched: list[Any] = []

    def get_blocks(request_id: str) -> Any:
        groups = (blocks[request_id],)
        return KVCacheBlocks(groups) if native_block_ids else SimpleNamespace(blocks=groups)

    scheduler.kv_cache_manager = SimpleNamespace(
        get_blocks=get_blocks,
        block_pool=SimpleNamespace(touch=touched.extend, num_gpu_blocks=8),
        max_model_len=4096,
        enable_caching=False,
        watermark_blocks=0,
    )
    session = _add_scheduled_session(scheduler, make_multi_batch_request())
    output = SimpleNamespace(num_scheduled_tokens={"session-0": 3, "session-0:1": 2})

    metadata = attach_gr_stage_metadata(scheduler, output, session)

    assert metadata is not None
    assert metadata.request_ids == ("session-0", "session-0:1")
    assert metadata.kv_blocks == ((11, 12), (21,))
    assert [block.block_id for block in touched] == [11, 12, 21]
    assert [[block.block_id for block in group] for group in session._kv_dispatch_leases[0]] == [
        [12, 11],
        [21],
    ]


def test_caller_formed_batch_rejects_effective_scheduling_budget() -> None:
    request = make_multi_batch_request()
    scheduler = _scheduler()
    scheduler.scheduler_config.max_num_seqs = 2
    scheduler.scheduler_config.max_num_batched_tokens = 64
    scheduler.max_num_scheduled_tokens = 4

    with pytest.raises(GRAdmissionError, match="effective native scheduling token budget"):
        add_gr_session(scheduler, request)

    assert not getattr(scheduler, "_gr_v1_sessions", {})


def test_caller_formed_batch_rejects_partial_native_schedule() -> None:
    request = make_multi_batch_request()
    scheduler = _scheduler()
    scheduler.scheduler_config.max_num_seqs = 2
    scheduler.scheduler_config.max_num_batched_tokens = 8
    scheduler.requests["session-0:1"] = SimpleNamespace(
        request_id="session-0:1",
        is_prefill_chunk=False,
        num_prompt_tokens=2,
        num_computed_tokens=2,
    )
    session = _add_scheduled_session(scheduler, request)

    with pytest.raises(RuntimeError, match="split an atomic GR batch stage"):
        attach_gr_stage_metadata(scheduler, _scheduler_output(), session)


def test_session_rejects_native_chunked_prefill() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduler.requests[session.session_id].is_prefill_chunk = True

    with pytest.raises(RuntimeError, match="cannot schedule partial Prefill"):
        attach_gr_stage_metadata(scheduler, _scheduler_output(), session)


def _failure_result(batch_id: str = "session-0") -> BeamBatchResult:
    return BeamBatchResult(
        protocol_version=BEAM_BATCH_PROTOCOL_VERSION,
        batch_id=batch_id,
        output=None,
        failure=BeamBatchFailure("test_failure", "expected", None),
    )


def test_prefill_decode_lookahead_uses_device_dependency_without_cpu_update() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    native_request = scheduler.requests[session.session_id]

    native_request.num_output_placeholders = 1
    prefill_output = _scheduler_output()
    prefill = attach_gr_stage_metadata(scheduler, prefill_output, session)
    setattr(prefill_output, GR_STAGE_OUTPUT_ATTR, {session.session_id: prefill})

    assert prefill is not None
    assert prefill.kind == GRStageKind.PREFILL
    assert prefill.session_init is session.request
    assert prefill.input_device_state is None
    assert can_issue_gr_stage(scheduler, session)

    # Decode1 is issued before Prefill's Future is consumed by the CPU.
    native_request.num_output_placeholders = 2
    native_request.num_computed_tokens = 4
    decode_output = _scheduler_output()
    decode = attach_gr_stage_metadata(scheduler, decode_output, session)
    setattr(decode_output, GR_STAGE_OUTPUT_ATTR, {session.session_id: decode})

    assert decode is not None
    assert decode.kind == GRStageKind.DECODE
    assert decode.session_init is None
    assert decode.input_device_state == prefill.output_device_state
    assert session.in_flight_stages == 2
    assert not can_issue_gr_stage(scheduler, session)

    # Reaping old Prefill output opens one queue slot while Decode1 remains live.
    native_request.num_output_placeholders = 1
    worker_result = GRWorkerResult(
        session_id=session.session_id,
        dispatch_id=prefill.dispatch_id,
        stage_index=0,
        produced_token_count=1,
        device_state=GRDeviceStateRef(session.session_id, 0),
        finished=False,
        owner_generation=session.owner_generation,
    )
    model_output = SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: worker_result}})
    update_gr_from_output(scheduler, session, prefill_output, model_output)

    assert session.completed_stages == 1
    assert session.in_flight_stages == 1
    assert can_issue_gr_stage(scheduler, session)


def test_early_finish_stops_issue_and_drains_already_queued_stage() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    native_request = scheduler.requests[session.session_id]
    outputs = []
    for placeholders in (1, 2):
        native_request.num_output_placeholders = placeholders
        native_request.num_computed_tokens = native_request.num_prompt_tokens + placeholders - 1
        output = _scheduler_output()
        metadata = attach_gr_stage_metadata(scheduler, output, session)
        assert metadata is not None
        setattr(output, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
        outputs.append((output, metadata))

    terminal_result = _failure_result()
    first_result = GRWorkerResult(
        session_id=session.session_id,
        dispatch_id=outputs[0][1].dispatch_id,
        stage_index=0,
        produced_token_count=1,
        device_state=GRDeviceStateRef(session.session_id, 0),
        finished=True,
        terminal_result=terminal_result,
        owner_generation=session.owner_generation,
    )
    native_request.num_output_placeholders = 1
    update_gr_from_output(
        scheduler,
        session,
        outputs[0][0],
        SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: first_result}}),
    )

    assert session.status == GRSessionStatus.FINISHING
    assert not can_issue_gr_stage(scheduler, session)

    premature_output = EngineCoreOutput(
        request_id=session.session_id,
        new_token_ids=[],
        finish_reason=FinishReason.STOP,
    )
    premature_result = {
        0: EngineCoreOutputs(
            outputs=[premature_output],
            finished_requests={session.session_id},
        )
    }
    _finalize_ready_gr_session(scheduler, premature_result, session)

    assert not premature_output.finished
    assert premature_result[0].finished_requests is not None
    assert session.session_id not in premature_result[0].finished_requests

    queued_result = GRWorkerResult(
        session_id=session.session_id,
        dispatch_id=outputs[1][1].dispatch_id,
        stage_index=1,
        produced_token_count=0,
        device_state=GRDeviceStateRef(session.session_id, 1),
        finished=True,
        resources_released=True,
        owner_generation=session.owner_generation,
    )
    update_gr_from_output(
        scheduler,
        session,
        outputs[1][0],
        SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: queued_result}}),
    )

    assert session.status == GRSessionStatus.FINISHING
    assert session.completed_stages == 2
    assert session._pending_terminal_result == terminal_result
    assert _gr_session_ready_to_finalize(session)
    assert session.session_id in scheduler._gr_v1_sessions

    native_request = scheduler.requests[session.session_id]
    native_request.client_index = 0
    native_request.is_finished = lambda: False
    finished: list[tuple[str, object]] = []

    def finish_requests(request_id: str, status: object) -> list[Any]:
        finished.append((request_id, status))
        return [native_request]

    scheduler.finish_requests = finish_requests
    result: dict[int, Any] = {}
    _finalize_ready_gr_session(scheduler, result, session)

    assert finished
    assert native_request.num_output_placeholders == 0
    assert session.status == GRSessionStatus.FINISHED
    assert session.resource_status is GRResourceStatus.CLOSED
    assert session.session_id not in scheduler._gr_v1_sessions
    output = result[0].outputs[0]
    assert output.finished
    assert output.kv_transfer_params is not None
    assert output.kv_transfer_params["gr_batch_result"] == terminal_result


def test_unexpected_native_termination_drains_before_delivering_failure() -> None:
    class NativeScheduler:
        def __init__(self) -> None:
            native_request = _scheduler().requests["session-0"]
            native_request.client_index = 0
            self.scheduler_config = SimpleNamespace(
                async_scheduling=True, max_num_batched_tokens=4096
            )
            self.requests = {"session-0": native_request}
            self._gr_v1_sessions: dict[str, Any] = {}

        def update_gr_from_output(
            self, session: Any, scheduler_output: Any, model_output: Any
        ) -> Any:
            return update_gr_from_output(self, session, scheduler_output, model_output)

        def update_from_output(
            self,
            scheduler_output: Any,
            model_output: Any,
            *args: Any,
            **kwargs: Any,
        ) -> dict[int, EngineCoreOutputs]:
            metadata = getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR)["session-0"]
            if metadata.stage_index != 0:
                return {0: EngineCoreOutputs(outputs=[])}

            finished_request = self.requests.pop("session-0")
            _sync_gr_sessions_after_native_finish(
                self,
                [finished_request],
                SimpleNamespace(name="FINISHED_STOPPED"),
            )
            return {
                0: EngineCoreOutputs(
                    outputs=[
                        EngineCoreOutput(
                            request_id="session-0",
                            new_token_ids=[2],
                            finish_reason=FinishReason.STOP,
                        )
                    ],
                    finished_requests={"session-0"},
                )
            }

    class GRNativeScheduler(GRSchedulerMixin, NativeScheduler):
        __init__ = NativeScheduler.__init__

    scheduler = GRNativeScheduler()
    request = make_batch_request()
    request.items[0].request.client_index = 0
    session = _add_scheduled_session(scheduler, request)
    outputs = []
    for placeholders in (1, 2):
        scheduler.requests[session.session_id].num_output_placeholders = placeholders
        scheduler.requests[session.session_id].num_computed_tokens = 3 + placeholders - 1
        scheduler_output = _scheduler_output()
        metadata = attach_gr_stage_metadata(scheduler, scheduler_output, session)
        assert metadata is not None
        setattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
        outputs.append(scheduler_output)

    prefill = getattr(outputs[0], GR_STAGE_OUTPUT_ATTR)[session.session_id]
    worker_result = GRWorkerResult(
        session.session_id,
        prefill.dispatch_id,
        prefill.stage_index,
        1,
        prefill.output_device_state,
        False,
        owner_generation=session.owner_generation,
    )
    premature_result = scheduler.update_from_output(
        outputs[0],
        SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: worker_result}}),
    )

    assert session.status == GRSessionStatus.FINISHING
    assert session.terminal_result_pending
    assert session.session_id in scheduler._gr_v1_sessions
    assert len(session._in_flight_dispatches) == 1
    assert not premature_result[0].outputs[0].finished
    assert premature_result[0].finished_requests is not None
    assert session.session_id not in premature_result[0].finished_requests

    successor = getattr(outputs[1], GR_STAGE_OUTPUT_ATTR)[session.session_id]
    drained = GRWorkerResult(
        session.session_id,
        successor.dispatch_id,
        successor.stage_index,
        0,
        successor.output_device_state,
        True,
        resources_released=True,
        owner_generation=session.owner_generation,
    )
    terminal_result = scheduler.update_from_output(
        outputs[1], SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: drained}})
    )

    assert session.resource_status is GRResourceStatus.CLOSED
    assert session.session_id not in scheduler._gr_v1_sessions
    final_output = terminal_result[0].outputs[0]
    assert final_output.finished
    failure = final_output.kv_transfer_params["gr_batch_result"].failure
    assert failure is not None
    assert failure.code == "native_termination_without_gr_result"
    assert f"Native batch member {session.session_id} terminated" in failure.message


def test_partial_prefill_rejected_before_dispatch_or_worker_allocation() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduler.requests[session.session_id].is_prefill_chunk = True
    with pytest.raises(RuntimeError, match="partial Prefill"):
        attach_gr_stage_metadata(scheduler, _scheduler_output(), session)
    assert not session._in_flight_dispatches
    assert not session.worker_resources_allocated
    assert session.issued_stages == 0


def test_recompute_is_rejected_after_beam_initialization() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    native_request = scheduler.requests[session.session_id]

    native_request.num_output_placeholders = 1
    prefill_output = _scheduler_output()
    prefill = attach_gr_stage_metadata(scheduler, prefill_output, session)
    assert prefill is not None
    setattr(prefill_output, GR_STAGE_OUTPUT_ATTR, {session.session_id: prefill})
    native_request.num_output_placeholders = 0
    update_gr_from_output(
        scheduler,
        session,
        prefill_output,
        SimpleNamespace(
            **{
                GR_WORKER_RESULT_ATTR: {
                    session.session_id: GRWorkerResult(
                        session_id=session.session_id,
                        dispatch_id=prefill.dispatch_id,
                        stage_index=prefill.stage_index,
                        produced_token_count=1,
                        device_state=prefill.output_device_state,
                        finished=False,
                        owner_generation=session.owner_generation,
                    )
                }
            }
        ),
    )

    latest_device_state = session.latest_device_state
    native_request.is_prefill_chunk = True
    recompute_output = _scheduler_output()
    with pytest.raises(RuntimeError, match="recompute"):
        attach_gr_stage_metadata(scheduler, recompute_output, session)
    assert session.issued_stages == 1
    assert session.latest_device_state == latest_device_state
    assert session.completed_stages == 1
    assert not session._in_flight_dispatches


def test_backend_configuration_error_uses_request_error_channel() -> None:
    request = make_batch_request()
    errors: list[object] = []
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(gr_trie_count=1),
        vllm_config=SimpleNamespace(
            additional_config={
                "vllm_gr": {"gr": {"beam_width": [128] * 3, "candidate_width": [128] * 3}}
            },
            scheduler_config=SimpleNamespace(async_scheduling=False),
        ),
        batch_queue=deque(maxlen=2),
        batch_queue_size=2,
        _handle_request_preproc_error=lambda native_request: errors.append(native_request),
    )

    GREngineCore.submit_gr_session(engine, request)

    assert errors == [request.items[0].request]


def test_gr_submission_disables_native_stop_ownership() -> None:
    from vllm.v1.request import Request

    request = make_batch_request()
    source = request.items[0].request
    assert source.sampling_params is not None
    source.sampling_params.stop_token_ids = [2]
    added: list[Any] = []

    def preprocess(owned: EngineCoreRequest) -> tuple[Request]:
        assert owned is not source
        assert owned.sampling_params is not source.sampling_params
        return (Request.from_engine_core_request(owned, block_hasher=None),)

    engine = SimpleNamespace(
        scheduler=SimpleNamespace(gr_trie_count=1, gr_batch_admission=lambda *_: nullcontext()),
        vllm_config=SimpleNamespace(
            additional_config={
                "vllm_gr": {"gr": {"beam_width": [128] * 3, "candidate_width": [128] * 3}}
            },
            scheduler_config=SimpleNamespace(async_scheduling=True),
        ),
        batch_queue=deque(maxlen=2),
        batch_queue_size=2,
        preprocess_add_request=preprocess,
        add_request=lambda processed: added.append(processed),
    )
    publish_test_limits(engine.vllm_config, "cuda")

    GREngineCore.submit_gr_session(engine, request)

    assert len(added) == 1
    assert added[0].sampling_params.ignore_eos
    assert added[0].sampling_params.stop_token_ids == []
    assert source.sampling_params.stop_token_ids == [2]


def test_forced_prefix_reset_is_rejected_while_gr_session_is_active() -> None:
    class ResetScheduler:
        def __init__(self) -> None:
            self._gr_v1_sessions = {
                "session-0": SimpleNamespace(
                    status=GRSessionStatus.RUNNING,
                    resource_status=GRResourceStatus.RUNNING,
                    in_flight_stages=1,
                )
            }
            self.calls: list[bool] = []

        def reset_prefix_cache(
            self, reset_running_requests: bool = False, reset_connector: bool = False
        ) -> bool:
            self.calls.append(reset_running_requests)
            return True

    class GRResetScheduler(GRSchedulerMixin, ResetScheduler):
        __init__ = ResetScheduler.__init__

    scheduler = GRResetScheduler()

    assert not scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler.calls == []
    assert scheduler.reset_prefix_cache(reset_running_requests=False)
    assert scheduler.calls == [False]


@pytest.mark.l1
def test_prefix_reset_after_drain_preserves_waiting_gr_sessions() -> None:
    request = make_batch_request(max_tokens=3)
    queued = GRSessionState(request.batch_id, request, max_decode_steps=2)

    class ResetScheduler:
        def __init__(self) -> None:
            self._gr_v1_sessions = {queued.session_id: queued}
            self.calls: list[bool] = []

        def reset_prefix_cache(
            self, reset_running_requests: bool = False, reset_connector: bool = False
        ) -> bool:
            self.calls.append(reset_running_requests)
            return True

    class GRResetScheduler(GRSchedulerMixin, ResetScheduler):
        __init__ = ResetScheduler.__init__

    scheduler = GRResetScheduler()
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler.calls == [True]
    assert scheduler._gr_v1_sessions[queued.session_id] is queued


def test_native_abort_all_result_cleans_unscheduled_gr_session() -> None:
    scheduler = _scheduler()
    session = add_gr_session(scheduler, make_batch_request())

    _sync_gr_sessions_after_native_finish(
        scheduler,
        [scheduler.requests[session.session_id]],
        SimpleNamespace(name="FINISHED_ABORTED"),
    )

    assert session.status == GRSessionStatus.ABORTED
    assert session.resource_status is GRResourceStatus.CLOSED
    assert session.session_id not in scheduler._gr_v1_sessions


def test_native_shutdown_preserves_none_abort_selector() -> None:
    scheduler = _scheduler()

    request_ids = _expand_gr_abort_request_ids(
        scheduler,
        None,
        SimpleNamespace(name="FINISHED_ABORTED"),
    )

    assert request_ids is None


def test_native_abort_overrides_a_pending_gr_terminal_result() -> None:
    scheduler = _scheduler()
    session = add_gr_session(scheduler, make_batch_request())
    session.status = GRSessionStatus.FINISHING
    session.terminal_result_pending = True
    session._pending_terminal_result = _failure_result()

    _sync_gr_sessions_after_native_finish(
        scheduler,
        [scheduler.requests[session.session_id]],
        SimpleNamespace(name="FINISHED_ABORTED"),
    )

    assert session.status == GRSessionStatus.ABORTED
    assert not session.terminal_result_pending
    assert session.resource_status is GRResourceStatus.CLOSED
    assert session.session_id not in scheduler._gr_v1_sessions


def test_internal_gr_finalization_preserves_the_pending_terminal_result() -> None:
    scheduler = _scheduler()
    session = add_gr_session(scheduler, make_batch_request())
    session.status = GRSessionStatus.FINISHING
    session.terminal_result_pending = True
    session._pending_terminal_result = _failure_result()
    setattr(scheduler, _GR_FINALIZING_IDS_ATTR, {session.session_id})

    _sync_gr_sessions_after_native_finish(
        scheduler,
        [scheduler.requests[session.session_id]],
        SimpleNamespace(name="FINISHED_ERROR"),
    )

    assert session.status == GRSessionStatus.FINISHING
    assert session.terminal_result_pending
    assert session.session_id in scheduler._gr_v1_sessions


def test_abort_adapters_retry_internal_id_after_frontend_routing_disappears() -> None:
    internal_id = "internal-randomized-id"
    sync_calls = []
    async_calls = []
    frontend = SimpleNamespace(abort_requests=lambda ids, internal: [])
    core = SimpleNamespace(
        abort_requests=lambda ids: sync_calls.append(ids),
        call_utility=lambda method, sid: True,
    )

    async def abort(ids: list[str]) -> None:
        async_calls.append(ids)

    async def retired(method: str, sid: str) -> bool:
        return True

    async_core = SimpleNamespace(abort_requests_async=abort, call_utility_async=retired)
    for _ in range(2):
        abort_gr_session_sync(
            SimpleNamespace(output_processor=frontend, engine_core=core), internal_id
        )
        asyncio.run(
            abort_gr_session_async(
                SimpleNamespace(output_processor=frontend, engine_core=async_core), internal_id
            )
        )
    assert sync_calls == async_calls == [[internal_id], [internal_id]]


def test_terminal_result_restores_untyped_multiprocess_payload() -> None:
    request = make_batch_request()
    expected = _failure_result()
    wire_value = msgspec.to_builtins(expected)
    assert isinstance(wire_value, list)

    output = SimpleNamespace(kv_transfer_params={"gr_batch_result": wire_value})

    assert _terminal_result(request, output) == expected


def test_sync_wait_uses_the_native_external_output_id() -> None:
    request = make_batch_request()
    request.items[0].request.external_req_id = "external-request"
    expected = _failure_result()
    calls = 0

    def step() -> list[SimpleNamespace]:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise AssertionError("wait did not accept the external request ID")
        return [
            SimpleNamespace(
                request_id="external-request",
                finished=True,
                kv_transfer_params={"gr_batch_result": expected},
            )
        ]

    result = wait_gr_session_sync(
        SimpleNamespace(step=step),
        request.batch_id,
        SyncGRSessionHandle(request),
    )

    assert result == expected
    assert calls == 1


@pytest.mark.l1
def test_mp_submit_without_beam_never_sends_or_starts_tasks() -> None:
    client = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={},
            parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_backend="ray"),
        ),
        _send_input=Mock(),
        _ensure_stats_update_task=Mock(),
        _ensure_output_queue_task=Mock(),
    )
    with pytest.raises(GRAdmissionError, match="gr.beam_width"):
        sync_mp_submit_gr_session(client, make_batch_request())
    with pytest.raises(GRAdmissionError, match="gr.beam_width"):
        asyncio.run(submit_gr_session_to_core_async(client, make_batch_request()))
    client._send_input.assert_not_called()
    client._ensure_stats_update_task.assert_not_called()
    client._ensure_output_queue_task.assert_not_called()


def test_sync_mp_submit_defaults_the_missing_client_index() -> None:
    register_engine_core_request_types()
    request = make_batch_request()
    sent = []
    client = SimpleNamespace(
        vllm_config=worker_config(GRConfig(beam_max_width=4)),
        is_dp=False,
        _send_input=lambda request_type, payload: sent.append((request_type, payload)),
    )

    sync_mp_submit_gr_session(client, request)

    assert request.items[0].request.client_index == 0
    assert len(sent) == 1
    assert sent[0][1] is request


def _ranked_batch(first: int | None, second: int) -> BeamBatchRequest:
    batch = make_batch_request()
    item = make_batch_request(request_id="member-1").items[0]
    batch.items[0].request.data_parallel_rank = first
    item.request.data_parallel_rank = second
    return msgspec.structs.replace(
        batch, items=(batch.items[0], msgspec.structs.replace(item, item_index=1))
    )


@pytest.mark.l1
@pytest.mark.parametrize("first", [None, 1])
def test_dp_submit_rejects_mixed_ranks_before_routing(first: int | None) -> None:
    from vllm_gr.v1.engine.beam_admission import validate_gr_request
    from vllm_gr.v1.engine.beam_session_client import submit_gr_session_sync

    batch = _ranked_batch(first, 0)
    for submit in (submit_gr_session_sync, sync_mp_submit_gr_session):
        with pytest.raises(ValueError, match="data_parallel_rank"):
            submit(SimpleNamespace(), batch)
    with pytest.raises(ValueError, match="data_parallel_rank"):
        validate_gr_request(batch)
    with pytest.raises(ValueError, match="data_parallel_rank"):
        asyncio.run(submit_gr_session_to_core_async(SimpleNamespace(), batch))


@pytest.mark.l1
def test_empty_batch_rejected_before_registration() -> None:
    from vllm_gr.v1.engine.beam_session_client import (
        submit_gr_session_async,
        submit_gr_session_sync,
    )

    batch = msgspec.structs.replace(make_batch_request(), items=())
    for submit in (submit_gr_session_sync, sync_mp_submit_gr_session):
        with pytest.raises(ValueError, match="must not be empty"):
            submit(SimpleNamespace(), batch)
    with pytest.raises(ValueError, match="must not be empty"):
        asyncio.run(submit_gr_session_async(SimpleNamespace(), batch))


def test_async_dp_submit_starts_stats_task_before_first_request() -> None:
    register_engine_core_request_types()
    request = _ranked_batch(0, 0)
    events: list[tuple[Any, ...]] = []

    async def send_input(request_type: Any, payload: Any, engine: Any) -> None:
        events.append(("send", request_type, payload, engine))

    async def send_first_request(payload: Any) -> None:
        events.append(("first", payload))

    def route(native_request: Any) -> bytes:
        assert native_request is request.items[0].request
        assert native_request.data_parallel_rank == 0
        return b"engine-0"

    client = SimpleNamespace(
        vllm_config=worker_config(GRConfig(beam_max_width=4)),
        client_index=2,
        current_wave=7,
        engines_running=False,
        first_req_send_socket=SimpleNamespace(send=send_first_request),
        _ensure_stats_update_task=lambda: events.append(("stats",)),
        _ensure_output_queue_task=lambda: events.append(("output",)),
        get_core_engine_for_request=route,
        _send_input=send_input,
    )

    asyncio.run(submit_gr_session_to_core_async(client, request))

    assert events[0] == ("stats",)
    assert events[1][0] == "first"
    assert events[2][0] == "send"
    assert events[2][2] is request
    assert events[2][3] == b"engine-0"
    assert events[3:] == [("output",)]
    assert request.items[0].request.client_index == 2
    assert request.items[0].request.current_wave == 7


def test_active_prefill_validates_worker_receipt_identity() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduled = _scheduler_output()
    metadata = attach_gr_stage_metadata(scheduler, scheduled, session)
    assert metadata is not None
    setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
    result = GRWorkerResult(
        session.session_id,
        metadata.dispatch_id + 1,
        metadata.stage_index,
        0,
        metadata.output_device_state,
        False,
        owner_generation=session.owner_generation,
    )
    output = SimpleNamespace()
    setattr(output, GR_WORKER_RESULT_ATTR, {session.session_id: result})
    completion = update_gr_from_output(scheduler, session, scheduled, output)
    assert completion.finished
    assert "different dispatch" in completion.error
    assert session.completed_stages == 1
    assert session.worker_resources_allocated


@pytest.mark.parametrize("has_mapping", [False, True])
def test_missing_worker_receipt_fails_without_confirming_tokens(has_mapping: bool) -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduled = _scheduler_output()
    metadata = attach_gr_stage_metadata(scheduler, scheduled, session)
    assert metadata is not None
    setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
    output = SimpleNamespace(**({GR_WORKER_RESULT_ATTR: {}} if has_mapping else {}))

    completion = update_gr_from_output(scheduler, session, scheduled, output)

    assert completion.finished and "omitted GRWorkerResult" in (completion.error or "")
    assert not _gr_session_ready_to_finalize(session)
    assert not session._in_flight_dispatches
    assert session.resource_status is GRResourceStatus.DRAINING
    assert session._pending_terminal_result is not None
    assert session._pending_terminal_result.failure is not None
    assert session._pending_terminal_result.failure.code == "worker_protocol_error"


def test_active_prefill_rejects_missing_token_without_terminal() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduled = _scheduler_output()
    metadata = attach_gr_stage_metadata(scheduler, scheduled, session)
    assert metadata is not None
    setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
    output = SimpleNamespace()
    setattr(
        output,
        GR_WORKER_RESULT_ATTR,
        {
            session.session_id: GRWorkerResult(
                session.session_id,
                metadata.dispatch_id,
                metadata.stage_index,
                0,
                metadata.output_device_state,
                False,
                owner_generation=session.owner_generation,
            )
        },
    )
    completion = update_gr_from_output(scheduler, session, scheduled, output)
    assert completion.finished and "no token" in completion.error
    assert session.completed_stages == 1
    assert session.worker_resources_allocated
    assert not session._in_flight_dispatches


def test_native_kv_dispatch_lease_survives_abort_until_receipt() -> None:
    scheduler = _scheduler()
    block = SimpleNamespace(ref_cnt=1)

    def touch(blocks: Any) -> None:
        for value in blocks:
            value.ref_cnt += 1

    def free(blocks: Any) -> None:
        for value in blocks:
            value.ref_cnt -= 1

    scheduler.kv_cache_manager = SimpleNamespace(
        get_blocks=lambda req_id: SimpleNamespace(blocks=((block,),)),
        block_pool=SimpleNamespace(touch=touch, free_blocks=free, num_gpu_blocks=8),
        max_model_len=4096,
        enable_caching=False,
        watermark_blocks=0,
    )
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduled = _scheduler_output()
    metadata = attach_gr_stage_metadata(scheduler, scheduled, session)
    assert block.ref_cnt == 2
    free((block,))  # Native abort/preemption drops its request reference.
    session.status = GRSessionStatus.ABORTED
    assert block.ref_cnt == 1
    setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
    update_gr_from_output(scheduler, session, scheduled, SimpleNamespace())
    assert block.ref_cnt == 0
    update_gr_from_output(scheduler, session, scheduled, SimpleNamespace())
    assert block.ref_cnt == 0


@pytest.mark.l1
def test_ascend_user_kv_requires_fixed_widths_and_a_single_request_capture() -> None:
    scheduler = _scheduler()
    policy = AscendUserKVAdmissionPolicy({1: 3}, frozenset({4}))
    scheduler._gr_user_kv_cache = UserKVCache(Mock(), UserKVConfig(True, "test", 1, 1), 2, policy)
    batch = make_batch_request()
    ref = UserKVRef("a", "v1", 3, history_token_digest([1, 2, 3]), "reuse")
    batch.items[0].request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: ref.to_wire()}

    for field in ("dynamic_beam_widths", "per_parent_beam_widths"):
        params = msgspec.structs.replace(batch.beam_params, **{field: (4, 2, 4)})
        with pytest.raises(GRAdmissionError, match="fixed Beam width"):
            add_gr_session(scheduler, msgspec.structs.replace(batch, beam_params=params))

    params = msgspec.structs.replace(batch.beam_params, beam_width=8)
    with pytest.raises(GRAdmissionError, match="captured xllm"):
        add_gr_session(scheduler, msgspec.structs.replace(batch, beam_params=params))

    params = msgspec.structs.replace(
        batch.beam_params, dynamic_beam_widths=(4, 4, 4), per_parent_beam_widths=(4, 4, 4)
    )
    add_gr_session(scheduler, msgspec.structs.replace(batch, beam_params=params))


@pytest.mark.l1
def test_user_kv_native_prefill_admission_restores_methods_on_failure() -> None:
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=2)
    history, tail = pool.get_new_blocks(2)
    empty = KVCacheBlocks(([],))
    allocations = []

    def allocate_slots(*_args, **kwargs):
        allocations.append(kwargs)
        return kwargs["new_computed_blocks"]

    manager = SimpleNamespace(
        block_pool=pool,
        empty_kv_cache_blocks=empty,
        create_kv_cache_blocks=KVCacheBlocks,
        get_blocks=lambda _: KVCacheBlocks(([history, tail],)),
        get_computed_blocks=Mock(return_value=(empty, 0, 0)),
        allocate_slots=allocate_slots,
        max_model_len=32,
        enable_caching=True,
        num_kv_cache_groups=1,
        watermark_blocks=0,
        prefix_cache_lookup_enabled=Mock(return_value=False),
    )
    prefill_bounds = {1: 3, 3: 3}
    policy = AscendUserKVAdmissionPolicy(prefill_bounds, frozenset({4}))
    cache = UserKVCache(manager, UserKVConfig(True, "test", 1, 1), 2, policy)
    digest = history_token_digest([1, 2, 3])
    populate = UserKVRef("a", "v1", 3, digest, "populate")
    batch = make_batch_request()
    request = batch.items[0].request
    request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: populate.to_wire()}
    scheduler = _scheduler()
    scheduler.block_size = scheduler.cache_config.block_size = 2
    scheduler.max_num_active_reqs = 1
    scheduler.kv_cache_manager = manager
    scheduler.max_num_scheduled_tokens = 1
    with pytest.raises(GRAdmissionError, match="requires opt-in"):
        add_gr_session(scheduler, batch)
    scheduler._gr_user_kv_cache = cache
    state = cache.admit(request, populate.to_wire())
    cache.commit_prefill(state, cache.plan_prefill(state, 3), request.request_id, ())
    cache.stage(state, request.request_id, (history.block_id, tail.block_id))
    pool.free_blocks((history, tail))
    assert cache.publish(state)
    cache.release(state)

    ordinary = scheduler.requests[request.request_id]
    with gr_admission(scheduler):
        assert manager.allocate_slots(ordinary, 1, new_computed_blocks=empty) is empty
    assert "delay_cache_blocks" not in allocations[-1]

    reuse = UserKVRef("a", "v1", 3, digest, "reuse")
    request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: reuse.to_wire()}
    session = add_gr_session(scheduler, batch)
    native = scheduler.requests[request.request_id]
    native.num_computed_tokens = 0
    lookup = manager.get_computed_blocks
    queues = scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting
    budget = scheduler.max_num_scheduled_tokens
    scheduler.pause_state = PauseState.PAUSED_ALL
    with gr_admission(scheduler):
        assert manager.get_computed_blocks is lookup
        assert getattr(scheduler, "_gr_owner", None) is None
    scheduler.pause_state = PauseState.UNPAUSED
    with pytest.raises(RuntimeError, match="native schedule failed"), gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 1
        blocks, computed, boundary = manager.get_computed_blocks(native, None)
        assert (blocks.blocks, computed, boundary) == (((history,),), 2, 0)
        unrelated = SimpleNamespace(request_id="other")
        assert manager.get_computed_blocks(unrelated, 2) == (empty, 0, 0)
        lookup.assert_called_once_with(unrelated, 2)
        manager.prefix_cache_lookup_enabled.assert_not_called()
        assert (
            manager.allocate_slots(
                native, 1, new_computed_blocks=blocks, num_new_computed_tokens=computed
            )
            is blocks
        )
        assert allocations[-1]["delay_cache_blocks"] is True
        assert not cache.evict_idle(session.user_kv.source)
        raise RuntimeError("native schedule failed")
    assert manager.allocate_slots is allocate_slots
    assert manager.get_computed_blocks is lookup
    for restored, original in zip(
        (scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting),
        queues,
        strict=True,
    ):
        assert restored is original
    assert scheduler.max_num_scheduled_tokens == budget
    assert manager.get_computed_blocks(native) == (empty, 0, 0)
    cache.release(session.user_kv)
    assert cache.reset(pool.reset_prefix_cache)
    prefill_bounds.clear()
    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 0

    class NativeUpdate:
        def update_from_output(self, *_args):
            return {}

    native.client_index = 0
    native.is_finished = lambda: False
    scheduler.finish_requests = lambda request_id, _: scheduler.requests.pop(request_id)

    class GRNativeUpdate(GRSchedulerMixin, NativeUpdate):
        pass

    migrated: Any = object.__new__(GRNativeUpdate)
    migrated.__dict__.update(vars(scheduler))
    scheduler = migrated
    result = GRNativeUpdate.update_from_output(
        cast(NativeUpdate, scheduler), SimpleNamespace(), SimpleNamespace()
    )
    terminal = result[0].outputs[0].kv_transfer_params["gr_batch_result"]
    assert terminal.failure.code == "user_kv_admission"
    assert not scheduler._gr_v1_sessions


@pytest.mark.l1
def test_user_kv_idle_eviction_retries_native_allocation_without_owner() -> None:
    scheduler = _scheduler()
    scheduler.max_num_scheduled_tokens = 8
    request = scheduler.requests["session-0"]
    blocks = object()
    allocate = Mock(side_effect=[None, blocks])
    evict_idle = Mock(return_value=True)
    scheduler.kv_cache_manager = SimpleNamespace(allocate_slots=allocate)
    scheduler._gr_user_kv_cache = SimpleNamespace(evict_idle=evict_idle)

    with gr_admission(scheduler):
        assert scheduler.kv_cache_manager.allocate_slots(request, 1) is blocks

    assert allocate.call_args_list == [call(request, 1), call(request, 1)]
    evict_idle.assert_called_once_with(None)
    assert scheduler.kv_cache_manager.allocate_slots is allocate
    assert not scheduler._gr_v1_sessions


@pytest.mark.l1
@pytest.mark.parametrize(
    ("scenario", "failure_message"),
    [
        pytest.param("cold-fits", None, id="cold-fits"),
        pytest.param("no-cold-graph", "exact TND Prefill capture for Q=4", id="no-cold-graph"),
        pytest.param("borrowed-source", "cannot safely reclaim", id="borrowed-source"),
        pytest.param("cold-no-capacity", "capacity on the cold Prefill retry", id="no-capacity"),
    ],
)
def test_user_kv_full_history_pressure_retries_once_or_releases_owner(
    scenario: str, failure_message: str | None
) -> None:
    batch = make_batch_request(max_tokens=3, prompt_token_ids=[1, 2, 3, 4])
    following_batch = make_batch_request(max_tokens=1, request_id="session-1", prompt_token_ids=[5])
    request = batch.items[0].request
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=2)
    history = pool.get_new_blocks(2)
    empty = KVCacheBlocks(([],))
    tables = {request.request_id: history}
    attempts = []

    def allocate_slots(
        native, query, *, new_computed_blocks, num_new_computed_tokens, num_lookahead_tokens, **_
    ):
        adopted = new_computed_blocks.blocks[0]
        # Model native capacity for the single dense group in this test.
        extent = native.num_computed_tokens + num_new_computed_tokens + query + num_lookahead_tokens
        needed = (extent + 1) // 2 - len(adopted)
        free = pool.get_num_free_blocks()
        attempts.append((native.request_id, num_new_computed_tokens, needed, free))
        if needed > free:
            return None
        pool.touch(adopted)
        blocks = pool.get_new_blocks(needed)
        tables[native.request_id] = [*adopted, *blocks]
        return KVCacheBlocks((blocks,))

    manager = SimpleNamespace(
        block_pool=pool,
        empty_kv_cache_blocks=empty,
        create_kv_cache_blocks=KVCacheBlocks,
        get_computed_blocks=lambda _request, _max_hit_length=None: (empty, 0, 0),
        get_blocks=lambda request_id: KVCacheBlocks((tables[request_id],)),
        allocate_slots=allocate_slots,
        max_model_len=32,
        enable_caching=True,
        num_kv_cache_groups=1,
        watermark_blocks=0,
        prefix_cache_lookup_enabled=lambda _: False,
    )
    bounds = {2: 4, 4: 4}
    policy = AscendUserKVAdmissionPolicy(bounds, frozenset({4}))
    cache = UserKVCache(manager, UserKVConfig(True, "test", 1, 2), 2, policy)
    digest = history_token_digest([1, 2, 3, 4])
    populate = UserKVRef("a", "v1", 4, digest, "populate")
    published = cache.admit(request, populate.to_wire())
    cache.commit_prefill(published, cache.plan_prefill(published, 4), request.request_id, ())
    cache.stage(published, request.request_id, tuple(block.block_id for block in history))
    pool.free_blocks(tables.pop(request.request_id))
    assert cache.publish(published)

    if scenario == "no-cold-graph":
        del bounds[4]
    elif scenario == "borrowed-source":
        pool.touch(history[-1:])
    elif scenario == "cold-no-capacity":
        pool.get_new_blocks(1)
    original_refs = [block.ref_cnt for block in history]

    reuse = UserKVRef("a", "v1", 4, digest, "reuse")
    request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: reuse.to_wire()}
    scheduler = _scheduler()
    scheduler.block_size = scheduler.cache_config.block_size = 2
    scheduler.max_num_active_reqs = 1
    scheduler.kv_cache_manager = manager
    scheduler._gr_user_kv_cache = cache
    scheduler.max_num_scheduled_tokens = 8
    native = scheduler.requests[request.request_id]
    native.num_prompt_tokens = 4
    native.num_computed_tokens = 0
    native.client_index = 0
    native.is_finished = lambda: False
    successor = _RequestStub(
        **{**vars(native), "request_id": following_batch.batch_id, "num_prompt_tokens": 1}
    )
    scheduler.requests[successor.request_id] = successor
    scheduler.waiting = FCFSRequestQueue([native, successor])
    owner = add_gr_session(scheduler, batch)
    waiting = add_gr_session(scheduler, following_batch)
    state = owner.user_kv
    assert state is not None

    def finish_requests(request_ids: str | list[str], _status: object) -> None:
        for request_id in [request_ids] if isinstance(request_ids, str) else request_ids:
            scheduler.waiting.remove(scheduler.requests.pop(request_id))
            pool.free_blocks(tables.pop(request_id, ()))

    scheduler.finish_requests = finish_requests

    def schedule_once() -> SimpleNamespace:
        output = SimpleNamespace(
            num_scheduled_tokens={}, total_num_scheduled_tokens=0, finished_req_ids=set()
        )
        with gr_admission(scheduler):
            if scheduler.max_num_scheduled_tokens:
                selected = next(iter(scheduler.waiting))
                hits, computed, _ = manager.get_computed_blocks(selected, None)
                query = selected.num_prompt_tokens - computed
                allocated = manager.allocate_slots(
                    selected, query, new_computed_blocks=hits, num_new_computed_tokens=computed
                )
                if allocated is not None:
                    selected.num_computed_tokens = selected.num_prompt_tokens
                    output.num_scheduled_tokens[selected.request_id] = query
                    output.total_num_scheduled_tokens = query
        stages = {}
        for request_id in output.num_scheduled_tokens:
            session = scheduler._gr_v1_sessions[request_id]
            stages[request_id] = attach_gr_stage_metadata(scheduler, output, session)
        setattr(output, GR_STAGE_OUTPUT_ATTR, stages)
        attach_gr_retirement(scheduler, output)
        return output

    class NativeUpdate:
        def update_from_output(self, *_args):
            return {}

    class GRNativeUpdate(GRSchedulerMixin, NativeUpdate):
        pass

    migrated = object.__new__(GRNativeUpdate)
    migrated_attributes: Any = vars(migrated)
    migrated_attributes.update(vars(scheduler))
    scheduler = migrated
    # A partial hit needs exactly one ownership check, including when the
    # source is borrowed or the platform later rejects the cold shape.
    (saved,) = cache._entries.values()
    with patch.object(cache, "_idle", wraps=cache._idle) as idle:
        failed = schedule_once()
    idle.assert_called_once_with(saved)
    assert not attempts
    assert not failed.num_scheduled_tokens
    assert not owner.worker_resources_allocated
    assert scheduler._gr_owner == owner.session_id
    assert waiting.resource_status is GRResourceStatus.WAITING

    if scenario in ("cold-fits", "cold-no-capacity"):
        assert state.retry_cold_prefill and not owner.terminal_result_pending
        assert [block.ref_cnt for block in history] == [0, 0]
        failed = schedule_once()
        assert attempts == ([(owner.session_id, 0, 3, 3)] if scenario == "cold-fits" else [])
    else:
        assert not state.retry_cold_prefill
        assert [block.ref_cnt for block in history] == original_refs

    if failure_message is None:
        assert failed.num_scheduled_tokens == {owner.session_id: 4}
        stage = getattr(failed, GR_STAGE_OUTPUT_ATTR)[owner.session_id]
        assert stage.user_kv_managed and stage.user_kv_cached_tokens == 0
        receipt = GRWorkerResult(
            session_id=owner.session_id,
            dispatch_id=stage.dispatch_id,
            stage_index=stage.stage_index,
            produced_token_count=1,
            device_state=stage.output_device_state,
            finished=False,
            owner_generation=owner.owner_generation,
        )
        completion = update_gr_from_output(
            scheduler,
            owner,
            failed,
            SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {owner.session_id: receipt}}),
        )
        assert completion.error is None
        abort_gr_session(scheduler, owner.session_id)
        retirement = schedule_once()
        assert not retirement.num_scheduled_tokens and scheduler._gr_owner == owner.session_id
        assert waiting.resource_status is GRResourceStatus.WAITING
        notice = getattr(retirement, GR_RETIRE_OUTPUT_ATTR)
        ack = GRRetireResult(notice.session_id, notice.owner_generation, notice.retire_id, True)
        GRNativeUpdate.update_from_output(
            cast(NativeUpdate, scheduler),
            retirement,
            SimpleNamespace(**{GR_RETIRE_RESULT_ATTR: ack}),
        )
    else:
        assert not failed.num_scheduled_tokens
        assert getattr(failed, GR_RETIRE_OUTPUT_ATTR, None) is None
        assert owner.terminal_result_pending and not owner.issued_stages
        attempt_count = len(attempts)
        assert not schedule_once().num_scheduled_tokens
        assert len(attempts) == attempt_count
        result = GRNativeUpdate.update_from_output(
            cast(NativeUpdate, scheduler), failed, SimpleNamespace()
        )
        (output,) = result[0].outputs
        failure = output.kv_transfer_params["gr_batch_result"].failure
        assert failure.code == "user_kv_admission" and failure_message in failure.message
        assert (
            GRNativeUpdate.update_from_output(
                cast(NativeUpdate, scheduler), failed, SimpleNamespace()
            )
            == {}
        )

    assert owner.session_id not in scheduler.requests
    assert owner.session_id not in scheduler._gr_v1_sessions
    assert scheduler._gr_owner is None and state.pending is None
    following = schedule_once()
    assert following.num_scheduled_tokens == {waiting.session_id: 1}
    assert tables[waiting.session_id]
    assert waiting.owner_generation > owner.owner_generation
    assert scheduler._gr_owner == waiting.session_id
    assert len([attempt for attempt in attempts if attempt[0] == owner.session_id]) == (
        1 if scenario == "cold-fits" else 0
    )


@pytest.mark.l1
@pytest.mark.parametrize("unexpected_export", [False, True], ids=["decode", "prefill-export"])
def test_dense_user_kv_rejection_preserves_previous_history(unexpected_export: bool) -> None:
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=2)
    previous, staged, tail = pool.get_new_blocks(3)
    empty = KVCacheBlocks(([],))
    manager = SimpleNamespace(
        block_pool=pool,
        get_blocks=lambda _: KVCacheBlocks(([previous],)),
        create_kv_cache_blocks=KVCacheBlocks,
        empty_kv_cache_blocks=empty,
        get_computed_blocks=lambda _request, _max_hit_length=None: (empty, 0, 0),
        allocate_slots=lambda *_a, **_kw: empty,
        max_model_len=32,
        enable_caching=True,
        num_kv_cache_groups=1,
        watermark_blocks=0,
        prefix_cache_lookup_enabled=lambda _: False,
    )
    policy = AscendUserKVAdmissionPolicy({1: 3, 3: 3}, frozenset({4}))
    cache = UserKVCache(manager, UserKVConfig(True, "test", 1, 2), 2, policy)
    batch = make_batch_request()
    request = batch.items[0].request
    digest = history_token_digest([1, 2])
    old_ref = UserKVRef("a", "v1", 2, digest, "populate")
    old = cache.admit(request, old_ref.to_wire())
    cache.commit_prefill(old, cache.plan_prefill(old, 3), request.request_id, ())
    cache.stage(old, request.request_id, (previous.block_id,))
    pool.free_blocks((previous,))
    assert cache.publish(old)

    scheduler = _scheduler()
    scheduler.block_size = scheduler.cache_config.block_size = 2
    scheduler.max_num_active_reqs = 1
    scheduler.kv_cache_manager = manager
    scheduler._gr_user_kv_cache = cache
    scheduler.max_num_scheduled_tokens = 8
    manager.get_blocks = lambda _: KVCacheBlocks(([staged, tail],))
    new_ref = UserKVRef("a", "v2", 2, digest, "populate")
    request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: new_ref.to_wire()}
    session = add_gr_session(scheduler, batch)
    state = session.user_kv
    assert state is not None
    native = scheduler.requests[session.session_id]

    def dispatch(tokens: int, *, inject_export: bool = False):
        scheduled = SimpleNamespace(num_scheduled_tokens={session.session_id: tokens})
        if inject_export:
            # A dense Prefill must never export GDN state into the previous history.
            scheduled.mamba_prefill_checkpoints = {0: {native.request_id: (2, previous.block_id)}}
        metadata = attach_gr_stage_metadata(scheduler, scheduled, session)
        assert metadata is not None
        setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
        return scheduled, metadata

    with gr_admission(scheduler):
        assert manager.allocate_slots(native, 3) is empty
        assert state.checkpoint_plan == CheckpointPlan("pages", native.request_id, 2)
        prefill, sent_prefill = dispatch(3, inject_export=unexpected_export)
    if unexpected_export:
        assert prefill.mamba_prefill_checkpoints is None
        assert not can_issue_gr_stage(scheduler, session)
    receipt = GRWorkerResult(
        session_id=session.session_id,
        dispatch_id=sent_prefill.dispatch_id,
        stage_index=sent_prefill.stage_index,
        produced_token_count=1,
        device_state=sent_prefill.output_device_state,
        finished=False,
        owner_generation=session.owner_generation,
    )
    update_gr_from_output(
        scheduler,
        session,
        prefill,
        SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: receipt}}),
    )
    if unexpected_export:
        assert state.pending is None
    else:
        assert state.pending is not None and state.pending.blocks == (staged,)
        assert (previous.ref_cnt, staged.ref_cnt, tail.ref_cnt) == (1, 2, 1)

        native.num_computed_tokens += 1
        decode, sent_decode = dispatch(1)
        terminal = BeamBatchResult(
            BEAM_BATCH_PROTOCOL_VERSION,
            session.session_id,
            output=None,
            failure=BeamBatchFailure(
                "user_kv_replay_rejected", "live Decode graph unavailable", None
            ),
        )
        rejected = GRWorkerResult(
            session_id=session.session_id,
            dispatch_id=sent_decode.dispatch_id,
            stage_index=sent_decode.stage_index,
            produced_token_count=0,
            device_state=None,
            finished=True,
            terminal_result=terminal,
            owner_generation=session.owner_generation,
        )
        update_gr_from_output(
            scheduler,
            session,
            decode,
            SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: rejected}}),
        )
        assert state.pending is not None and staged.ref_cnt == 2
    assert not session._in_flight_dispatches
    assert not _gr_session_ready_to_finalize(session)
    _acknowledge_retirement(scheduler, session)
    assert _gr_session_ready_to_finalize(session)

    def finish_requests(request_id: str, _status: object) -> None:
        scheduler.requests.pop(request_id)
        pool.free_blocks((tail, staged))

    native.client_index = 0
    native.is_finished = lambda: False
    scheduler.finish_requests = finish_requests
    result: dict[int, Any] = {}
    _finalize_ready_gr_session(scheduler, result, session)
    output = result[0].outputs[0]
    assert output.finish_reason is FinishReason.ERROR
    batch_result = output.kv_transfer_params["gr_batch_result"]
    if unexpected_export:
        assert batch_result.failure.code == "user_kv_checkpoint"
    else:
        assert batch_result == terminal
    assert state.pending is None
    assert (previous.ref_cnt, staged.ref_cnt, tail.ref_cnt) == (1, 0, 0)
    for version, expected in (("v1", ((previous,),)), ("v2", ())):
        reuse = UserKVRef("a", version, 2, digest, "reuse")
        query = cache.admit(request, reuse.to_wire())
        selection = cache.plan_prefill(query, 3)
        assert cache.computed_blocks(selection) == expected

    next_batch = make_batch_request()
    scheduler.requests.update(_scheduler().requests)
    next_session = _add_scheduled_session(scheduler, next_batch)
    assert next_session.resource_status is GRResourceStatus.RUNNING
    assert next_session.owner_generation > session.owner_generation


@pytest.mark.l1
def test_user_kv_reset_waits_for_managed_session_retirement() -> None:
    native_reset = Mock(return_value=False)
    reset_history = Mock(side_effect=lambda callback: callback())

    class ResetScheduler:
        def __init__(self) -> None:
            self._gr_user_kv_cache = SimpleNamespace(reset=reset_history)
            self._gr_v1_sessions = {
                "managed": SimpleNamespace(user_kv=object(), issued_stages=(0,)),
            }

        def reset_prefix_cache(
            self, reset_running_requests: bool = False, reset_connector: bool = False
        ) -> bool:
            return bool(native_reset(reset_running_requests))

    class GRResetScheduler(GRSchedulerMixin, ResetScheduler):
        __init__ = ResetScheduler.__init__

    scheduler = GRResetScheduler()
    assert not scheduler.reset_prefix_cache()
    reset_history.assert_not_called()
    native_reset.assert_not_called()

    scheduler._gr_v1_sessions.clear()
    assert not scheduler.reset_prefix_cache(reset_running_requests=True)
    reset_history.assert_called_once()
    native_reset.assert_called_once_with(True)


@pytest.mark.parametrize("num_groups", [1, 2])
@pytest.mark.parametrize("num_leases", [1, 2])
@pytest.mark.parametrize("native_first", [False, True])
@pytest.mark.parametrize("shared_prefix", [False, True])
@pytest.mark.parametrize("status", [GRSessionStatus.ABORTED, GRSessionStatus.FINISHING])
@pytest.mark.parametrize("native_block_ids", [False, True])
@pytest.mark.parametrize("cache_pattern", ["uncached", "cached", "mixed"])
def test_dispatch_lease_preserves_native_eviction_order(
    num_groups: int,
    num_leases: int,
    native_first: bool,
    shared_prefix: bool,
    status: GRSessionStatus,
    native_block_ids: bool,
    cache_pattern: str,
) -> None:
    def resources() -> tuple[BlockPool, list[Any], list[Any]]:
        pool = BlockPool(num_gpu_blocks=3 * num_groups + 2, enable_caching=True, hash_block_size=16)
        blocks = pool.get_new_blocks(3 * num_groups)
        # Physical block IDs deliberately differ from prompt order.
        groups = [
            [blocks[start + 2], blocks[start], blocks[start + 1]]
            for start in range(0, len(blocks), 3)
        ]
        for group_id, group in enumerate(groups):
            for index, block in enumerate(group):
                if cache_pattern == "cached" or (cache_pattern == "mixed" and index == 0):
                    block_hash = make_block_hash_with_group_id(
                        BlockHash(block.block_id.to_bytes(32, "big")), group_id
                    )
                    block.set_block_hash(block_hash)
                    pool.cached_block_hash_to_block.insert(block_hash, block)
        if shared_prefix:
            pool.touch([groups[0][0]])
        managers = [
            SimpleNamespace(
                req_to_blocks={"session-0": group},
                num_cached_block={},
                _partial_hit_reqs={},
                block_pool=pool,
            )
            for group in groups
        ]
        return pool, groups, managers

    def native_free(managers: list[Any]) -> None:
        for manager in managers:
            manager.pop_blocks_for_free = MethodType(
                SingleTypeKVCacheManager.pop_blocks_for_free, manager
            )
            SingleTypeKVCacheManager.free(manager, "session-0")

    reference, _, reference_managers = resources()
    native_free(reference_managers)
    expected = [block.block_id for block in reference.free_block_queue.get_all_free_blocks()]
    pool, groups, managers = resources()
    scheduler = _scheduler()
    kv = KVCacheBlocks(tuple(groups)) if native_block_ids else SimpleNamespace(blocks=groups)
    scheduler.kv_cache_manager = SimpleNamespace(
        get_blocks=lambda _: kv,
        block_pool=pool,
        max_model_len=4096,
        enable_caching=False,
        watermark_blocks=0,
    )
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduled = []
    for _ in range(num_leases):
        output = _scheduler_output()
        refs_before = [block.ref_cnt for group in groups for block in group]
        m = attach_gr_stage_metadata(scheduler, output, session)
        assert m is not None
        expected_blocks = (
            tuple(tuple(block.block_id for block in group) for group in groups)
            if num_groups == 1
            else None
        )
        assert m.kv_blocks == expected_blocks
        assert [block.ref_cnt for group in groups for block in group] == [
            count + 1 for count in refs_before
        ]
        setattr(output, GR_STAGE_OUTPUT_ATTR, {session.session_id: m})
        scheduled.append(output)
        scheduler.requests[session.session_id].num_computed_tokens += 1
    session.status = status
    if native_first:
        native_free(managers)
    for output in reversed(scheduled):
        update_gr_from_output(scheduler, session, output, SimpleNamespace())
    if not native_first:
        native_free(managers)
    assert [block.block_id for block in pool.free_block_queue.get_all_free_blocks()] == expected
    assert not session._kv_dispatch_leases
    before = [block.ref_cnt for block in pool.blocks]
    for output in scheduled:
        update_gr_from_output(scheduler, session, output, SimpleNamespace())
    assert [block.ref_cnt for block in pool.blocks] == before
    assert all(block.ref_cnt == 0 for block in pool.blocks if block.block_id in expected)
    if shared_prefix:
        assert groups[0][0].ref_cnt == 1
    assert [block.block_id for block in pool.get_new_blocks(len(expected))] == expected


def test_async_output_cache_never_hashes_generated_placeholders() -> None:
    calls: list[int] = []
    scheduler = _scheduler()
    scheduler.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(num_gpu_blocks=8),
        max_model_len=64,
        enable_caching=True,
        cache_blocks=lambda request, count: calls.append(count),
    )
    add_gr_session(scheduler, make_batch_request())
    cache = scheduler.kv_cache_manager.cache_blocks
    add_gr_session(scheduler, make_batch_request(request_id="session-1"))
    assert scheduler.kv_cache_manager.cache_blocks is cache
    gr = SimpleNamespace(gr_batch_request=object(), num_prompt_tokens=31)
    cache(gr, 30)
    cache(gr, 32)
    cache(SimpleNamespace(), 32)
    assert calls == [30, 31, 32]


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "type",
        "identity",
        "score",
        "positive_infinity",
        "negative_infinity",
        "missing_score",
        "unexpected_score",
        "unrequested_parent",
        "finish_reason",
        "length",
        "both",
        "negative_token",
        "negative_parent",
        "parent_width",
        "parent_length",
        "stop",
        "protocol",
        "empty_failure",
        "neither",
    ],
)
def test_terminal_transport_validates_inproc_and_wire_equally(wire: bool, fault: str) -> None:
    from vllm_gr.v1.beam.batch_contracts import (
        BeamBatchOutput,
        BeamOutputSequence,
        BeamRequestOutput,
    )

    request = make_batch_request()
    seq = BeamOutputSequence((1, 2, 3), -1.0, (0, 0, 0), "length", None)
    valid_sequence = seq
    if fault == "type":
        seq = msgspec.structs.replace(seq, token_ids=(True, 2, 3))
    elif fault == "score":
        seq = msgspec.structs.replace(seq, cumulative_logprob=float("nan"))
    elif fault in ("positive_infinity", "negative_infinity"):
        score = float("inf") if fault == "positive_infinity" else -float("inf")
        seq = msgspec.structs.replace(seq, cumulative_logprob=score)
    elif fault == "missing_score":
        seq = msgspec.structs.replace(seq, cumulative_logprob=None)
    elif fault == "unexpected_score":
        request = msgspec.structs.replace(
            request,
            output_options=msgspec.structs.replace(
                request.output_options, include_cumulative_logprob=False
            ),
        )
        valid_sequence = msgspec.structs.replace(seq, cumulative_logprob=None)
    elif fault == "unrequested_parent":
        request = msgspec.structs.replace(
            request,
            output_options=msgspec.structs.replace(
                request.output_options, include_parent_beam_indices=False
            ),
        )
        valid_sequence = msgspec.structs.replace(seq, parent_beam_indices=())
    elif fault == "finish_reason":
        seq = msgspec.structs.replace(seq, finish_reason="stop")
    elif fault == "length":
        seq = msgspec.structs.replace(seq, token_ids=(1, 2))
    elif fault == "negative_token":
        seq = msgspec.structs.replace(seq, token_ids=(-1, 2, 3))
    elif fault in ("negative_parent", "parent_width", "parent_length"):
        parents = {"negative_parent": (-1, 0, 0), "parent_width": (4, 0, 0), "parent_length": (0,)}
        seq = msgspec.structs.replace(seq, parent_beam_indices=parents[fault])
    elif fault == "stop":
        seq = msgspec.structs.replace(seq, stop_token_id=2)
    item = BeamRequestOutput(
        0,
        "other" if fault == "identity" else request.batch_id,
        (valid_sequence, seq),
    )
    result = BeamBatchResult(
        BEAM_BATCH_PROTOCOL_VERSION,
        request.batch_id,
        BeamBatchOutput((item,)),
        _failure_result().failure if fault == "both" else None,
    )
    if fault == "protocol":
        result = msgspec.structs.replace(result, protocol_version=BEAM_BATCH_PROTOCOL_VERSION + 1)
    elif fault == "empty_failure":
        result = msgspec.structs.replace(
            result,
            output=None,
            failure=msgspec.structs.replace(_failure_result().failure, code=" "),
        )
    elif fault == "neither":
        result = msgspec.structs.replace(result, output=None)
    payload = msgspec.to_builtins(result) if wire else result
    with pytest.raises((ValueError, TypeError)):
        _terminal_result(request, SimpleNamespace(kv_transfer_params={"gr_batch_result": payload}))


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize("budget", [1, 2, 3])
@pytest.mark.parametrize(
    "scores,parents", [(False, False), (False, True), (True, False), (True, True)]
)
def test_terminal_transport_accepts_requested_optional_fields(
    wire: bool, budget: int, scores: bool, parents: bool
) -> None:
    from vllm_gr.v1.beam.batch_contracts import (
        BeamBatchOutput,
        BeamOutputSequence,
        BeamRequestOutput,
    )

    request = make_batch_request(max_tokens=budget)
    request = msgspec.structs.replace(
        request,
        output_options=msgspec.structs.replace(
            request.output_options,
            include_cumulative_logprob=scores,
            include_parent_beam_indices=parents,
        ),
    )
    sequence = BeamOutputSequence(
        tuple(range(budget)),
        -1.0 if scores else None,
        (0,) * budget if parents else (),
        "length",
        None,
    )
    result = BeamBatchResult(
        request.protocol_version,
        request.batch_id,
        BeamBatchOutput((BeamRequestOutput(0, request.batch_id, (sequence,)),)),
        None,
    )
    payload = msgspec.to_builtins(result) if wire else result
    assert (
        _terminal_result(request, SimpleNamespace(kv_transfer_params={"gr_batch_result": payload}))
        == result
    )


pytestmark = pytest.mark.cpu_test
