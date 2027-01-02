# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def,no-untyped-call"
"""Hybrid Beam requests on the native prefix cache, driven through the native Scheduler."""

from __future__ import annotations

import random
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import msgspec
import numpy as np
import pytest
from vllm import SamplingParams
from vllm.v1.engine import FinishReason
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from tests.helpers.beam_requests import make_batch_request, make_multi_batch_request
from tests.v1.engine.test_async_scheduling_scheduler import (
    _hybrid_checkpoint_scheduler,
    receipt,
    release_receipt,
)
from tests.v1.engine.test_gr_admission_queue import worker_receipt
from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR, GR_WORKER_RESULT_ATTR
from vllm_gr.v1.core.sched import beam_async_scheduler
from vllm_gr.v1.core.sched.beam_async_scheduler import _make_failure_result
from vllm_gr.v1.core.sched.beam_session import GRSessionStatus
from vllm_gr.v1.engine import user_kv_init

pytestmark = pytest.mark.cpu_test

BLOCK = 16
STATE_GROUPS = (0, 2)
ATTENTION = 1


def _scheduler(tmp_path, **options):
    options.setdefault("max_len", 256)
    return _hybrid_checkpoint_scheduler(tmp_path, user_kv=False, **options)


def _natives(scheduler, batch):
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher

    if not hasattr(kv_cache_utils, "NONE_HASH"):
        kv_cache_utils.init_none_hash(sha256)
    natives = []
    for index, item in enumerate(batch.items):
        tokens = np.array(item.request.prompt_token_ids, dtype=np.int32)
        item.request.sampling_params.ignore_eos = True
        item.request.sampling_params.stop_token_ids = []
        native = Request.from_engine_core_request(
            msgspec.structs.replace(item.request, prompt_token_ids=tokens),
            get_request_block_hasher(scheduler.hash_block_size, sha256),
        )
        native.gr_batch_request = batch
        native.gr_batch_member_index = index
        natives.append(native)
    return natives


def _submit(scheduler, name, prompt, steps=3, *, cache_salt=None, **sampling):
    batch = make_batch_request(steps, prompt_token_ids=list(prompt))
    request = batch.items[0].request
    request.request_id, request.cache_salt = name, cache_salt
    for field, value in sampling.items():
        setattr(request.sampling_params, field, value)
    (native,) = _natives(scheduler, msgspec.structs.replace(batch, batch_id=name))
    scheduler.add_request(native)
    return scheduler._gr_v1_sessions[name]


def _finish(scheduler, output):
    """Run the scheduled stage and every later one."""
    while True:
        result = scheduler.update_from_output(output, worker_receipt(scheduler, output))
        if not scheduler.has_requests():
            (terminal,) = [out for client in result.values() for out in client.outputs]
            return terminal.kv_transfer_params["gr_batch_result"].failure
        output = scheduler.schedule()


def _run(scheduler, name, prompt, steps=3, **options):
    """Return the reused and the saved prompt position of one complete request."""
    session = _submit(scheduler, name, prompt, steps, **options)
    output = scheduler.schedule()
    computed = len(prompt) - output.num_scheduled_tokens[name]
    metadata = getattr(output, GR_STAGE_OUTPUT_ATTR)[name]
    assert metadata.prefix_cached_tokens == session.prefix.computed_tokens == computed
    exports = output.mamba_prefill_checkpoints or {}
    offsets = {group[name][0] for group in exports.values()}
    if offsets:
        assert set(exports) == set(STATE_GROUPS) and len(offsets) == 1
    assert _finish(scheduler, output) is None
    return computed, computed + offsets.pop() if offsets else 0


@pytest.mark.l2
@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize("hash_block", [16, 8])
def test_later_request_reuses_the_longest_saved_prefix(tmp_path, steps, hash_block):
    # A smaller prefix_match_unit hashes finer, but still saves and reuses whole blocks.
    scheduler = _scheduler(tmp_path, hash_block_size=hash_block)
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    prompt = list(range(100, 140))
    assert _run(scheduler, "miss", prompt, steps) == (0, 32)
    assert _run(scheduler, "same", prompt, steps) == (32, 0)
    # The saved position is relative to the prompt, not to the computed suffix.
    longer = [*prompt[:36], *range(30)]
    assert _run(scheduler, "longer", longer, steps) == (32, 64)
    assert _run(scheduler, "again", longer, steps) == (64, 0)
    # Shares two pages, but no state was saved after the first one.
    assert _run(scheduler, "page", [*prompt[:20], *range(20)], steps) == (0, 32)
    assert _run(scheduler, "other", [1, *prompt[1:]], steps) == (0, 32)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    assert scheduler.reset_prefix_cache()
    assert _run(scheduler, "after-reset", prompt, steps) == (0, 32)


@pytest.mark.l2
@pytest.mark.parametrize(
    "tokens, saved", [(16, 0), (17, 0), (18, 16), (32, 16), (33, 16), (34, 32), (35, 32)]
)
def test_prefill_computes_at_least_two_tokens_after_a_hit(tmp_path, tokens, saved):
    scheduler = _scheduler(tmp_path)
    prompt = list(range(tokens))
    assert _run(scheduler, "miss", prompt) == (0, saved)
    assert _run(scheduler, "hit", prompt) == (saved, 0)
    # A longer request has saved a state that leaves only one token to this prompt.
    scheduler.reset_prefix_cache()
    assert _run(scheduler, "longer", [*prompt, *range(200, 216)])[0] == 0
    assert tokens - _run(scheduler, "shorter", prompt)[0] >= 2


@pytest.mark.l2
@pytest.mark.parametrize(
    "outcome",
    ["worker-failure", "no-token", "abort", "bad-export", "no-export", "missing-pin", "undrained"],
)
def test_unsuccessful_prefill_publishes_nothing(tmp_path, monkeypatch, outcome):
    scheduler = _scheduler(tmp_path)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    free = pool.get_num_free_blocks()
    prompt = list(range(40))
    bad_checkpoint = ("bad-export", "no-export", "missing-pin", "undrained")
    take = manager.take_mamba_prefill_checkpoints

    def exports():
        checkpoints, retained = take()
        if outcome == "bad-export":
            offset, destination = checkpoints[2]["bad"]
            checkpoints[2]["bad"] = (offset - 8, destination)
        elif outcome == "no-export":
            checkpoints = {}
        elif outcome == "missing-pin":
            retained.pop()
        elif outcome == "undrained":
            # Leave a registration behind. The next step would free its block again.
            group = manager.coordinator.single_type_managers[2]
            (block,) = [b for b in retained if b.block_id == checkpoints[2]["bad"][1]]
            group._pending_prefill_checkpoints["bad"] = (32, block)
        return checkpoints, retained

    session = _submit(scheduler, "bad", prompt)
    with (
        monkeypatch.context() as scoped,
        patch.object(beam_async_scheduler.logger, "error") as log,
    ):
        scoped.setattr(manager, "take_mamba_prefill_checkpoints", exports)
        output = scheduler.schedule()
    assert log.called is (outcome in bad_checkpoint)
    reserved = session.prefix.checkpoints
    assert len(reserved) == 2
    if outcome == "abort":
        scheduler.finish_requests("bad", RequestStatus.FINISHED_ABORTED)
    worker = receipt(output)
    results = getattr(worker, GR_WORKER_RESULT_ATTR)
    if outcome == "worker-failure":
        # The Worker sampled a token, but reports that the whole search failed.
        failed = _make_failure_result(session, "test", "search failed")
        results["bad"] = replace(results["bad"], terminal_result=failed)
    elif outcome == "no-token":
        results["bad"] = replace(results["bad"], produced_token_count=0, finished=True)
    elif outcome in bad_checkpoint:
        assert output.mamba_prefill_checkpoints is None
    assert not any(block.block_hash for block in reserved)
    final = scheduler.update_from_output(output, worker)
    while scheduler.has_requests():
        output = scheduler.schedule()
        final = scheduler.update_from_output(output, release_receipt(output))
    terminal = [out for client in final.values() for out in client.outputs]
    if outcome == "abort":
        assert not terminal
    else:
        assert terminal[0].finish_reason is FinishReason.ERROR
        if outcome in bad_checkpoint:
            failure = terminal[0].kv_transfer_params["gr_batch_result"].failure
            assert failure.code == "prefix_cache_checkpoint"
    assert all(block.ref_cnt == 0 and block.block_hash is None for block in reserved)
    assert pool.get_num_free_blocks() == free
    assert _run(scheduler, "next", prompt) == (0, 32)
    assert _run(scheduler, "hit", prompt) == (32, 0)


@pytest.mark.l2
@pytest.mark.parametrize("unexpected", ["export", "pin"])
def test_hit_that_plans_no_save_rejects_unexpected_checkpoints(tmp_path, monkeypatch, unexpected):
    scheduler = _scheduler(tmp_path)
    manager = scheduler.kv_cache_manager
    prompt = list(range(40))
    assert _run(scheduler, "seed", prompt) == (0, 32)
    _submit(scheduler, "hit", prompt)
    (other,) = manager.block_pool.get_new_blocks(1)
    exports = {group: {"hit": (0, 1)} for group in STATE_GROUPS}
    taken = (exports, []) if unexpected == "export" else ({}, [other])
    with monkeypatch.context() as scoped:
        scoped.setattr(manager, "take_mamba_prefill_checkpoints", lambda: taken)
        output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"hit": 8}
    assert output.mamba_prefill_checkpoints is None
    final = scheduler.update_from_output(output, receipt(output))
    while scheduler.has_requests():
        output = scheduler.schedule()
        final = scheduler.update_from_output(output, release_receipt(output))
    (terminal,) = [out for client in final.values() for out in client.outputs]
    failure = terminal.kv_transfer_params["gr_batch_result"].failure
    assert failure.code == "prefix_cache_checkpoint"


@pytest.mark.l2
@pytest.mark.parametrize("tokens", [30, 31, 46, 47])
def test_final_states_are_never_published(tmp_path, tokens):
    # Decode appends placeholder tokens, so these states may end on a block boundary.
    scheduler = _scheduler(tmp_path)
    prompt = list(range(tokens))
    session = _submit(scheduler, "first", prompt)
    output = scheduler.schedule()
    blocks = scheduler.kv_cache_manager.get_blocks("first").blocks
    live = [blocks[group][-1] for group in STATE_GROUPS]
    saved = session.prefix.checkpoints
    assert _finish(scheduler, output) is None
    assert all(block.block_hash is None for block in live)
    assert len(saved) == 2 and all(block.block_hash for block in saved)


@pytest.mark.l2
@pytest.mark.parametrize("tokens", [40, 48])
def test_prefix_is_not_visible_before_prefill_succeeds(tmp_path, tokens):
    scheduler = _scheduler(tmp_path)
    manager = scheduler.kv_cache_manager
    prompt = list(range(tokens))
    _submit(scheduler, "first", prompt)
    prefill = scheduler.schedule()
    assert not manager.block_pool.cached_block_hash_to_block._cache
    # Decode is scheduled before the Prefill result returns.
    decode = scheduler.schedule()
    assert not manager.block_pool.cached_block_hash_to_block._cache
    blocks = manager.get_blocks("first").blocks
    live = [blocks[group][-1] for group in STATE_GROUPS]
    before = manager.get_block_ids("first")
    scheduler.update_from_output(prefill, worker_receipt(scheduler, prefill))
    # Two pages and one state per GDN group. OneLA still reads the live states.
    published = [block.block_hash is not None for block in blocks[ATTENTION]]
    assert published[:2] == [True, True] and not any(published[2:])
    assert all(block.block_hash is None for block in live)
    assert len(manager.block_pool.cached_block_hash_to_block) == 4
    assert manager.get_block_ids("first") == before
    assert _finish(scheduler, decode) is None
    assert len(manager.block_pool.cached_block_hash_to_block) == 4


@pytest.mark.l2
def test_step_and_session_release_their_own_state_references(tmp_path):
    scheduler = _scheduler(tmp_path)
    scheduler.defer_block_free = True
    session = _submit(scheduler, "first", range(40))
    prefill = scheduler.schedule()
    reserved = session.prefix.checkpoints
    assert [block.ref_cnt for block in reserved] == [2, 2]
    # Decode is scheduled before the Prefill result returns. It collects no states.
    decode = scheduler.schedule()
    assert not decode.mamba_prefill_checkpoints and not session.prefix.retention_error
    assert [block.ref_cnt for block in reserved] == [2, 2]
    scheduler.update_from_output(prefill, worker_receipt(scheduler, prefill))
    assert [block.ref_cnt for block in reserved] == [1, 1]
    assert _finish(scheduler, decode) is None
    assert [block.ref_cnt for block in reserved] == [0, 0]
    assert all(block.block_hash for block in reserved)


@pytest.mark.l2
def test_batch_with_several_prompts_neither_reads_nor_fills_the_cache(tmp_path):
    scheduler = _scheduler(tmp_path)
    manager = scheduler.kv_cache_manager
    prompt = list(range(40))
    assert _run(scheduler, "seed", prompt) == (0, 32)
    entries = len(manager.block_pool.cached_block_hash_to_block)
    free = manager.block_pool.get_num_free_blocks()

    batch = make_multi_batch_request(3)
    for item in batch.items:
        item.request.prompt_token_ids = prompt if item.item_index == 0 else prompt[::-1]
    names = [item.request.request_id for item in batch.items]
    members = tuple(_natives(scheduler, batch))
    with scheduler.gr_batch_admission(batch, members):
        for native in members:
            scheduler.add_request(native)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == dict.fromkeys(names, 40)
    assert not output.mamba_prefill_checkpoints
    before = {name: manager.get_block_ids(name) for name in names}
    (metadata,) = getattr(output, GR_STAGE_OUTPUT_ATTR).values()
    assert metadata.prefix_cached_tokens == 0
    scheduler.update_from_output(output, worker_receipt(scheduler, output))
    decode = scheduler.schedule()
    assert {name: manager.get_block_ids(name) for name in names} == before
    assert _finish(scheduler, decode) is None
    assert len(manager.block_pool.cached_block_hash_to_block) == entries
    assert manager.block_pool.get_num_free_blocks() == free
    assert _run(scheduler, "hit", prompt) == (32, 0)


@pytest.mark.l2
@pytest.mark.parametrize("tokens", [34, 40, 64, 100])
def test_cache_never_rejects_or_delays_a_request_that_fits_without_it(tmp_path, tokens):
    prompt = list(range(tokens))
    pages = -(-(tokens + 2) // BLOCK)
    kept = []
    for usable in range(pages + 1, pages + 10):
        plain = _scheduler(tmp_path, usable=usable, prefix_caching=False)
        try:
            _submit(plain, "plain", prompt)
        except ValueError:
            fits = False
        else:
            fits = plain.schedule().num_scheduled_tokens == {"plain": tokens}
        assert fits is (usable >= pages + 2)
        if not fits:
            continue
        scheduler = _scheduler(tmp_path, usable=usable)
        # An unrelated prompt fills the pool with idle entries first.
        _run(scheduler, "other", prompt[::-1])
        kept.append((_run(scheduler, "miss", prompt)[1] > 0, _run(scheduler, "hit", prompt)[0] > 0))
        assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == usable
    # Saving needs two more blocks. A hit needs the same two to keep its source states.
    assert kept == [(False, False)] * 2 + [(True, True)] * 6


@pytest.mark.l2
@pytest.mark.parametrize(
    "usable, computed, saved", [(9, 0, 0), (10, 0, 0), (11, 32, 0), (12, 32, 0), (13, 32, 96)]
)
def test_hit_is_given_up_when_its_states_do_not_fit(tmp_path, usable, computed, saved):
    scheduler = _scheduler(tmp_path, usable=usable)
    prompt = list(range(100))
    assert _run(scheduler, "seed", prompt[:34]) == (0, 32)
    # Needs 7 pages and 2 final states. A hit keeps 2 older states, saving adds 2 more.
    assert _run(scheduler, "longer", prompt) == (computed, saved)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == usable


@pytest.mark.l2
def test_request_that_fits_only_without_the_cache_waits_for_busy_blocks(tmp_path):
    # Saving can never fit 9 blocks. Without it the prompt fits once the busy block is free.
    scheduler = _scheduler(tmp_path, usable=9)
    pool = scheduler.kv_cache_manager.block_pool
    busy = pool.get_new_blocks(1)
    session = _submit(scheduler, "x", range(100))
    assert not scheduler.schedule().num_scheduled_tokens
    assert session.status is GRSessionStatus.WAITING
    pool.free_blocks(busy)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"x": 100}
    assert _finish(scheduler, output) is None


@pytest.mark.l2
def test_oversized_cold_prefill_does_not_replace_a_waiting_hit(tmp_path):
    scheduler = _scheduler(tmp_path, usable=13)
    pool = scheduler.kv_cache_manager.block_pool
    prompt = list(range(100))
    assert _run(scheduler, "seed", prompt[:34]) == (0, 32)
    # The suffix fits this budget, the whole prompt does not.
    scheduler.max_num_scheduled_tokens = scheduler.scheduler_config.max_num_batched_tokens = 70
    busy = pool.get_new_blocks(4)
    session = _submit(scheduler, "longer", prompt)
    assert not scheduler.schedule().num_scheduled_tokens
    assert session.status is GRSessionStatus.WAITING
    pool.free_blocks(busy)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"longer": 68}
    assert _finish(scheduler, output) is None


@pytest.mark.l2
@pytest.mark.parametrize("seed", range(4))
def test_hits_read_the_content_that_was_written_under_eviction(tmp_path, seed):
    """Track what every block holds, and compare it with the prompt on each hit."""
    rng = random.Random(seed)
    scheduler = _scheduler(tmp_path, usable=26, hash_block_size=[16, 8][seed % 2])
    pool = scheduler.kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    roots = [[rng.randrange(9) for _ in range(90)] for _ in range(3)]
    content: dict[int, Any] = {}
    hits = 0
    for index in range(120):
        root = rng.choice(roots)
        prompt = [
            *root[: rng.randrange(1, 90)],
            *(rng.randrange(9) for _ in range(rng.randrange(20))),
        ]
        name = f"r{index}"
        _submit(scheduler, name, prompt)
        output = scheduler.schedule()
        computed = len(prompt) - output.num_scheduled_tokens[name]
        ids = scheduler.kv_cache_manager.get_block_ids(name)
        page = computed // BLOCK
        assert computed % BLOCK == 0
        if computed:
            hits += 1
            for i, block in enumerate(ids[ATTENTION][:page]):
                assert content[block] == ("page", prompt[: (i + 1) * BLOCK])
            for group in STATE_GROUPS:
                assert content[ids[group][page - 1]] == (group, prompt[:computed])
        for i, block in enumerate(ids[ATTENTION][page:], page):
            content[block] = ("page", prompt[: (i + 1) * BLOCK])
        exports = output.mamba_prefill_checkpoints or {}
        for group in STATE_GROUPS:
            content[ids[group][-1]] = (group, prompt)
            if exports:
                offset, block = exports[group][name]
                assert block not in {b for row in ids for b in row}
                content[block] = (group, prompt[: computed + offset])
        assert _finish(scheduler, output) is None
        assert pool.get_num_free_blocks() == free
    assert hits > 20


@pytest.mark.l2
def test_hits_are_reported_in_native_statistics(tmp_path):
    from vllm.v1.metrics.stats import PrefixCacheStats

    scheduler = _scheduler(tmp_path)
    scheduler.kv_cache_manager.collect_stats = True
    scheduler.kv_cache_manager.prefix_cache_stats = PrefixCacheStats()
    prompt = list(range(40))
    _run(scheduler, "miss", prompt)
    _run(scheduler, "hit", prompt)
    stats = scheduler.kv_cache_manager.prefix_cache_stats
    assert (stats.requests, stats.queries, stats.hits) == (2, 80, 32)


@pytest.mark.l1
@pytest.mark.parametrize("caching, user_kv", [(True, False), (False, False), (True, True)])
def test_core_binds_the_prefix_cache_only_without_user_kv(tmp_path, monkeypatch, caching, user_kv):
    from vllm_gr.v1.engine.core import GREngineCore

    scheduler = _hybrid_checkpoint_scheduler(tmp_path, user_kv=user_kv, prefix_caching=caching)
    scheduler._gr_hybrid_prefix_cache = None
    monkeypatch.setattr(
        "vllm_gr.v1.engine.worker_readiness.verify_engine_backend_readiness", lambda core: 2
    )
    monkeypatch.setattr(user_kv_init, "init_user_kv_cache", lambda core, config: None)
    core = SimpleNamespace(scheduler=scheduler, vllm_config=scheduler.vllm_config)
    GREngineCore._bind_gr_runtime(core)
    assert (scheduler._gr_hybrid_prefix_cache is not None) is (caching and not user_kv)


def _run_ordinary(scheduler, name, prompt):
    """Serve one native request that is not a Beam search."""
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher

    hasher = get_request_block_hasher(scheduler.hash_block_size, sha256)
    params = SamplingParams(max_tokens=1, ignore_eos=True)
    request = Request(name, list(prompt), params, None, block_hasher=hasher)
    scheduler.add_request(request)
    while scheduler.has_requests():
        output = scheduler.schedule()
        ids = list(output.num_scheduled_tokens)
        done = request.num_computed_tokens >= request.num_prompt_tokens
        tokens = [[7] if done else [] for _ in ids]
        scheduler.update_from_output(
            output, ModelRunnerOutput(req_ids=ids, sampled_token_ids=tokens)
        )


@pytest.mark.l2
def test_states_saved_inside_a_block_by_ordinary_requests_are_skipped(tmp_path):
    # GDN kernels export only on the 16-token grid, counted from the first computed token.
    scheduler = _scheduler(tmp_path, usable=40, hash_block_size=8, alignment=16)
    prompt = list(range(100, 200))
    _run(scheduler, "init-hash", [5] * 4)
    _run_ordinary(scheduler, "ordinary", prompt[:25])
    native = scheduler.kv_cache_manager.coordinator.find_longest_cache_hit
    request = _natives(scheduler, make_batch_request(3, prompt_token_ids=prompt[:60]))[0]
    assert native(request.block_hashes, 58)[1] == 24
    # Falls back to the older state at the last whole block.
    assert _run(scheduler, "beam", prompt[:60]) == (16, 48)
    _run_ordinary(scheduler, "ordinary-2", prompt[:57])
    # The state at 56 comes from the ordinary request, the one at 48 from Beam.
    assert _run(scheduler, "beam-2", prompt[:70]) == (48, 64)


@pytest.mark.l2
def test_beam_reuses_whole_blocks_of_ordinary_requests(tmp_path):
    scheduler = _scheduler(tmp_path, usable=40)
    prompt = list(range(100, 200))
    _run(scheduler, "init-hash", [5] * 4)
    _run_ordinary(scheduler, "ordinary", prompt[:40])
    assert _run(scheduler, "beam", prompt[:60]) == (32, 48)


@pytest.mark.l2
def test_request_options_limit_the_lookup(tmp_path):
    scheduler = _scheduler(tmp_path)
    prompt = list(range(40))
    assert _run(scheduler, "seed", prompt) == (0, 32)
    assert _run(scheduler, "skip", prompt, skip_reading_prefix_cache=True) == (0, 32)
    assert _run(scheduler, "salt", prompt, cache_salt="a") == (0, 32)
    assert _run(scheduler, "same-salt", prompt, cache_salt="a") == (32, 0)
    assert _run(scheduler, "other-salt", prompt, cache_salt="b") == (0, 32)
    _submit(scheduler, "limited", prompt)
    scheduler.requests["limited"].prefix_cache_hit_limit = 20
    output = scheduler.schedule()
    # No state was saved at 16, the only block boundary within the limit.
    assert output.num_scheduled_tokens == {"limited": 40}
    assert _finish(scheduler, output) is None


@pytest.mark.l2
@pytest.mark.parametrize("seeded", [False, True])
def test_failed_native_allocation_reserves_nothing_and_is_retried(tmp_path, monkeypatch, seeded):
    scheduler = _scheduler(tmp_path)
    manager = scheduler.kv_cache_manager
    prompt = list(range(100))
    if seeded:
        _run(scheduler, "seed", prompt[:34])
    free = manager.block_pool.get_num_free_blocks()
    session = _submit(scheduler, "x", prompt)
    with monkeypatch.context() as scoped:
        scoped.setattr(manager, "allocate_slots", lambda *args, **kwargs: None)
        for _ in range(2):
            output = scheduler.schedule()
            assert not output.num_scheduled_tokens and not output.mamba_prefill_checkpoints
            assert manager.block_pool.get_num_free_blocks() == free
            assert session.prefix.checkpoint_plan is None and not session.prefix.checkpoints
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"x": 68 if seeded else 100}
    assert _finish(scheduler, output) is None
    assert manager.block_pool.get_num_free_blocks() == free


@pytest.mark.l1
@pytest.mark.parametrize(
    "max_len, budget, scheduled, usable",
    [
        (18, 64, 64, False),
        (19, 64, 64, True),
        (64, 17, 64, False),
        (64, 18, 64, True),
        (64, 64, 17, False),
    ],
)
def test_startup_reports_whether_any_prefix_can_be_saved(
    tmp_path, max_len, budget, scheduled, usable
):
    scheduler = _scheduler(tmp_path)
    scheduler.kv_cache_manager.max_model_len = max_len
    scheduler.scheduler_config.max_num_batched_tokens = budget
    scheduler.max_num_scheduled_tokens = scheduled
    with patch.object(user_kv_init, "logger") as logger:
        user_kv_init.init_hybrid_prefix_cache(SimpleNamespace(scheduler=scheduler))
    assert (logger.info.called, logger.warning.called) == (usable, not usable)


@pytest.mark.l1
def test_startup_requires_a_dense_attention_group(tmp_path):
    scheduler = _scheduler(tmp_path)
    scheduler.beam_kv_cache_mapping = SimpleNamespace(full_attention_group_id=0)
    with pytest.raises(ValueError, match="one dense attention KV group"):
        user_kv_init.init_hybrid_prefix_cache(SimpleNamespace(scheduler=scheduler))


@pytest.mark.l1
def test_startup_rejects_a_block_size_off_the_state_grid(tmp_path):
    with pytest.raises(ValueError, match="multiple of the GDN checkpoint alignment"):
        _scheduler(tmp_path, alignment=24)
