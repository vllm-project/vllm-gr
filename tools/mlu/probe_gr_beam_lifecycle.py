# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Verify GR Beam cancellation, admission, and failure recovery on MLU."""

from __future__ import annotations

import argparse
import asyncio
import json
from contextlib import suppress
from dataclasses import replace
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import NoReturn

from msgspec.structs import replace as replace_struct
from probe_gr_beam import (
    BLOCK_SIZE,
    PUBLIC_VIDEO_SIDS,
    SID_BEGIN,
    SID_END,
    WIDTH,
    ProbeProfile,
    beam_profile,
    engine_options,
    fixture,
    fixture_prompts,
)
from transformers import AutoTokenizer
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.generate.base.serving import GenerateBaseServing
from vllm.entrypoints.openai.api_server import build_async_engine_client_from_engine_args
from vllm.entrypoints.openai.models.serving import BaseModelPath, OpenAIServingModels
from vllm.inputs import tokens_input
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchEngineError
from vllm_gr.entrypoints.beam_search.input_processor import BeamSearchInputProcessor
from vllm_gr.entrypoints.beam_search.protocol import OnlineBeamSearchRequest
from vllm_gr.entrypoints.gr import GRLLM
from vllm_gr.plugin import initialize_runtime
from vllm_gr.sampling_params import BeamSearchParams
from vllm_gr.v1.beam.batch_contracts import ADMISSION_REJECTED_CODE, materialize_beam_result
from vllm_gr.v1.beam.dispatch import GR_RETIRE_RESULT_ATTR, GR_WORKER_RESULT_ATTR

TIMEOUT = 30
WIDE_EXECUTION = {False: "MLUNativeBeamDecode", True: "MLUWidePagedBeamDecode"}


class _NativeDecodeProbeError(RuntimeError):
    """Trigger an error inside a wide Decode model forward."""


class LifecycleProbeExtension:
    def init_worker_extension(self):
        # UniProc puts the Worker and EngineCore in the same spawned process.
        # Wake the gated stage only after the native input thread enqueues ABORT.
        from vllm.v1.engine.core import EngineCoreProc

        self._lifecycle_abort = Event()
        self._lifecycle_gated_session = None
        run_input = EngineCoreProc.process_input_sockets

        @wraps(run_input)
        def trace_abort(core, *args, **kwargs):
            enqueue = core.aborts_queue.put_nowait

            def observe_enqueue(request_ids):
                enqueue(request_ids)
                ids = (request_ids,) if isinstance(request_ids, str) else request_ids
                if ids is not None and self._lifecycle_gated_session in ids:
                    self._lifecycle_abort.set()

            core.aborts_queue.put_nowait = observe_enqueue
            return run_input(core, *args, **kwargs)

        EngineCoreProc.process_input_sockets = trace_abort

    def lifecycle_probe_begin(self):
        runner = self.model_runner
        assert runner._gr_owner is None
        self._lifecycle_events = []
        self._lifecycle_prefill = {}
        self._lifecycle_gate = None
        self._lifecycle_fault = None
        self._lifecycle_fault_stage = 0
        self._lifecycle_fault_path = None
        self._lifecycle_shutdown_path = None
        execute = runner.execute_gr_stage
        sample = runner.sample_gr_stage
        retire = runner.retire_gr_stage
        shutdown = runner.shutdown

        def execute_stage(scheduled, *args, **kwargs):
            bindings = self._lifecycle_cache_bindings()
            owner = runner._gr_owner
            if (
                bindings
                and self._lifecycle_fault in ("execute", "paged_execute")
                and owner is not None
                and owner.last_stage.stage_index + 1 == self._lifecycle_fault_stage
            ):
                self._fail_during_wide_decode(execute, bindings, scheduled, *args, **kwargs)
            try:
                result = execute(scheduled, *args, **kwargs)
            finally:
                assert self._lifecycle_cache_bindings() == bindings
                self._lifecycle_check_wide_paged_reset()
            stage = runner._gr_owner.last_stage
            self._lifecycle_events.append(
                ["execute", stage.session_id, stage.owner_generation, stage.stage_index]
            )
            if stage.stage_index == 0:
                (request_id,) = stage.request_ids
                scheduled_tokens = scheduled.num_scheduled_tokens[request_id]
                self._lifecycle_prefill[stage.session_id] = {
                    "scheduled_tokens": scheduled_tokens,
                    "cached_tokens": stage.num_prompt_tokens - scheduled_tokens,
                }
            gate = self._lifecycle_gate
            if gate is not None and stage.stage_index == gate[1]:
                self._lifecycle_gate = None
                self._lifecycle_abort.clear()
                self._lifecycle_gated_session = stage.session_id
                gate[0].write_text(stage.session_id)
                received = self._lifecycle_abort.wait(TIMEOUT)
                self._lifecycle_gated_session = None
                if not received:
                    raise TimeoutError("EngineCore never enqueued ABORT for the gated MLU stage")
                self._lifecycle_events.append(["abort_enqueued", stage.session_id])
            self._lifecycle_raise("execute", stage.session_id, stage.stage_index)
            return result

        def sample_stage(*args, **kwargs):
            result = sample(*args, **kwargs)
            receipts = getattr(result, GR_WORKER_RESULT_ATTR)
            (receipt,) = receipts.values()
            self._lifecycle_events.append(
                ["sample", receipt.session_id, receipt.owner_generation, receipt.stage_index]
            )
            self._lifecycle_raise("sample", receipt.session_id, receipt.stage_index)
            if receipt.stage_index == 0:
                if self._lifecycle_fault == "stale_receipt":
                    self._lifecycle_fault = None
                    receipts[receipt.session_id] = replace(
                        receipt, owner_generation=receipt.owner_generation - 1
                    )
                    self._lifecycle_events.append(["stale_receipt", receipt.session_id])
            return result

        def retire_stage(*args, **kwargs):
            result = retire(*args, **kwargs)
            self._lifecycle_check_wide_paged_reset()
            receipt = getattr(result, GR_RETIRE_RESULT_ATTR)
            assert receipt.released
            self._lifecycle_events.append(["retire", receipt.session_id, receipt.owner_generation])
            return result

        def stop():
            shutdown()
            if self._lifecycle_shutdown_path is not None:
                assert runner._gr_owner is None and not runner._gr_ready
                assert runner._gr_attention_execution is None and runner.constraint_backend is None
                self._lifecycle_shutdown_path.write_text("runner_resources_released")

        runner.execute_gr_stage = execute_stage
        runner.sample_gr_stage = sample_stage
        runner.retire_gr_stage = retire_stage
        runner.shutdown = stop

    def lifecycle_probe_arm(self, kind, marker=None, shutdown_marker=None, gate_stage=0):
        assert self.model_runner._gr_owner is None
        if kind == "active_cancel":
            self._lifecycle_gate = (Path(marker), gate_stage)
        else:
            self._lifecycle_fault = kind
            self._lifecycle_fault_stage = gate_stage
            self._lifecycle_fault_path = None if marker is None else Path(marker)
            self._lifecycle_shutdown_path = (
                None if shutdown_marker is None else Path(shutdown_marker)
            )

    def _lifecycle_cache_bindings(self):
        from vllm_gr.v1.worker.mlu.native_decode import MLUNativeBeamDecode

        pool = self.model_runner._gr_attention_execution
        if not isinstance(pool, MLUNativeBeamDecode):
            return {}
        return {name: id(layer.kv_cache) for name, layer in pool._layers.items()}

    def _lifecycle_check_wide_paged_reset(self):
        from vllm_gr.v1.attention.backends.beam_attn_mlu import _ACTIVE_DECODE
        from vllm_gr.v1.worker.mlu.native_decode import MLUWidePagedBeamDecode

        pool = self.model_runner._gr_attention_execution
        if isinstance(pool, MLUWidePagedBeamDecode):
            assert _ACTIVE_DECODE.get() is None
            assert pool._paged._prompt_length is None
            assert pool._packed is None or pool._packed._prompt_length is None

    def _fail_during_wide_decode(self, execute, bindings, *args, **kwargs) -> NoReturn:
        from vllm_gr.v1.attention.backends.beam_attn_mlu import _ACTIVE_DECODE

        runner = self.model_runner
        original = runner.model.forward
        kind = self._lifecycle_fault

        def fail_forward(*args, **kwargs):
            scratch = self._lifecycle_cache_bindings()
            if kind == "paged_execute" and _ACTIVE_DECODE.get() is not None:
                assert scratch == bindings
                assert runner._gr_attention_execution._paged._prompt_length is not None
                raise _NativeDecodeProbeError("Injected model forward failure with paged KV active")
            assert scratch.keys() == bindings.keys()
            assert all(scratch[name] != bindings[name] for name in bindings)
            if kind == "paged_execute":
                return original(*args, **kwargs)
            raise _NativeDecodeProbeError("Injected model forward failure with scratch KV bound")

        runner.model.forward = fail_forward
        try:
            execute(*args, **kwargs)
        except _NativeDecodeProbeError:
            assert self._lifecycle_cache_bindings() == bindings
            self._lifecycle_check_wide_paged_reset()
            stage = runner._gr_owner.last_stage
            self._lifecycle_raise(kind, stage.session_id, stage.stage_index)
        finally:
            runner.model.forward = original
        raise AssertionError("Expected failure during the requested native Decode forward")

    def _lifecycle_raise(self, kind, session_id, stage_index):
        if self._lifecycle_fault == kind and self._lifecycle_fault_stage == stage_index:
            self._lifecycle_fault = None
            self._lifecycle_fault_path.write_text(session_id)
            raise RuntimeError(f"Injected MLU native {kind} exception for {session_id}")

    def lifecycle_probe_trace(self):
        from vllm_gr.v1.attention.backends.beam_attn_mlu import MLUPagedBeamKVPool
        from vllm_gr.v1.worker.mlu.native_decode import MLUWidePagedBeamDecode

        runner = self.model_runner
        events, self._lifecycle_events = self._lifecycle_events, []
        prefill, self._lifecycle_prefill = self._lifecycle_prefill, {}
        return {
            "events": events,
            "prefill": prefill,
            "owner_released": runner._gr_owner is None,
            "pending_sample": runner._gr_pending_stage_sample,
            "paged_decode": isinstance(
                runner._gr_attention_execution, (MLUPagedBeamKVPool, MLUWidePagedBeamDecode)
            ),
            "attention_execution": type(runner._gr_attention_execution).__name__,
            "native_requests": sorted(runner.req_states.req_id_to_index),
            "graph": runner.gr_graph_status(),
        }


def _serving(engine, model, profile_name):
    return GenerateBaseServing(
        engine_client=engine,
        request_logger=None,
        models=OpenAIServingModels(
            engine_client=engine,
            base_model_paths=[BaseModelPath(name=profile_name, model_path=str(model))],
        ),
    )


async def _idle_trace(engine):
    (trace,) = await engine.collective_rpc("lifecycle_probe_trace")
    assert trace["owner_released"] and not trace["native_requests"], trace
    assert not trace["pending_sample"], trace
    assert not engine.output_processor.has_unfinished_requests()
    assert not engine.output_processor.external_req_ids
    return trace


async def _online_result(serving, prompt, params, expected, label):
    async with asyncio.timeout(TIMEOUT):
        outputs = [output async for output in serving.beam_search(prompt, label, params)]
    (output,) = outputs
    assert output.finished and output.request_id == label
    paths = [tuple(candidate.token_ids) for candidate in output.outputs]
    assert len(paths) == len(expected) and set(paths) == expected, paths
    assert all(candidate.finish_reason == "length" for candidate in output.outputs)
    return {
        "paths": paths,
        "scores": [candidate.cumulative_logprob for candidate in output.outputs],
    }


def _check_completed_trace(events):
    assert [event[3] for event in events if event[0] == "execute"] == [0, 1, 2], events
    assert [event[0] for event in events] == ["execute", "sample"] * 3 + ["retire"], events
    assert len({event[1] for event in events}) == 1, events
    assert len({event[2] for event in events}) == 1, events


async def _online_success(serving, prompt, params, expected, label):
    result = await _online_result(serving, prompt, params, expected, label)
    trace = await _idle_trace(serving.engine_client)
    _check_completed_trace(trace["events"])
    return {
        **result,
        "events": trace["events"],
        "prefill": trace["prefill"][trace["events"][0][1]],
        "graph": trace["graph"],
        "paged_decode": trace["paged_decode"],
        "attention_execution": trace["attention_execution"],
    }


async def _concurrent(serving, prompt, alternate, params, expected, references):
    prompts = {"concurrent_original": prompt, "concurrent_alternate": alternate}
    results = await asyncio.gather(
        *(_online_result(serving, item, params, expected, label) for label, item in prompts.items())
    )
    trace = await _idle_trace(serving.engine_client)
    events = trace["events"]
    midpoint = len(events) // 2
    _check_completed_trace(events[:midpoint])
    _check_completed_trace(events[midpoint:])
    owners = [events[0], events[midpoint]]
    assert len({event[2] for event in owners}) == 2, events
    records = {}
    for label, result, reference in zip(prompts, results, references, strict=True):
        (session,) = (event[1] for event in owners if event[1].startswith(f"{label}-"))
        prefill = trace["prefill"][session]
        assert prefill == reference["prefill"] and prefill["cached_tokens"] == BLOCK_SIZE, prefill
        assert result["paths"] == reference["paths"], (result, reference)
        errors = [
            abs(observed - baseline)
            for observed, baseline in zip(result["scores"], reference["scores"], strict=True)
        ]
        assert all(error <= 0.05 for error in errors), (result, reference)
        records[label] = {**result, "prefill": prefill, "max_absolute_score_delta": max(errors)}
    return {"requests": records, "events": events}


async def _cancel(serving, prompt, params, work, *, waiting, gate_stage):
    engine = serving.engine_client
    if waiting:
        await engine.pause_generation(mode="keep", clear_cache=False)
    else:
        marker = work / "active-session"
        await engine.collective_rpc(
            "lifecycle_probe_arm", args=("active_cancel", str(marker), None, gate_stage)
        )

    name = "queued_cancel" if waiting else "active_cancel"
    stream = serving.beam_search(prompt, name, params)
    task = asyncio.create_task(anext(stream))
    try:
        async with asyncio.timeout(TIMEOUT):
            while not engine.output_processor.request_states:
                assert not task.done(), "Beam completed before cancellation was armed"
                await asyncio.sleep(0.001)
            (session,) = engine.output_processor.request_states
            if waiting:
                while await engine.engine_core.call_utility_async("is_gr_session_retired", session):
                    assert not task.done(), "Queued request was never admitted"
                    await asyncio.sleep(0.001)
                (probe,) = await engine.collective_rpc("lifecycle_probe_trace")
                assert not probe["events"] and probe["owner_released"], probe
            else:
                while not marker.is_file() or marker.read_text() != session:
                    assert not task.done(), "Cancellation missed the active stage"
                    await asyncio.sleep(0.001)
            assert task.cancel()
            with suppress(asyncio.CancelledError):
                output = await task
                raise AssertionError(f"Cancelled Beam returned a result: {output}")
            assert task.cancelled()
            assert await engine.engine_core.call_utility_async("is_gr_session_retired", session)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await stream.aclose()
        if waiting:
            await engine.resume_generation()

    trace = await _idle_trace(engine)
    events = trace["events"]
    if waiting:
        assert not events, events
    else:
        abort_index = next(
            index for index, event in enumerate(events) if event[0] == "abort_enqueued"
        )
        assert events[abort_index - 1][0] == "execute", events
        assert events[abort_index - 1][3] == gate_stage, events
        assert events[-1][0] == "retire" and len({event[1] for event in events}) == 1, events
        issued = [event[3] for event in events if event[0] == "execute"]
        assert issued == list(range(gate_stage + 1)), events
    return {"case": name, "session_id": session, "events": events, "graph": trace["graph"]}


async def _direct_admission(serving, prompt, params, legal):
    engine = serving.engine_client
    processor = BeamSearchInputProcessor(engine)

    async def request(label):
        return await processor.process_online_inputs(
            serving, OnlineBeamSearchRequest((prompt,), label, params)
        )

    async def submit(batch):
        async with asyncio.timeout(TIMEOUT):
            handle = await engine.submit_gr_session(batch)
            return await engine.wait_gr_session(batch.batch_id, handle)

    invalid = (
        ("two_steps", {"max_tokens": 2}),
        ("four_steps", {"max_tokens": 4}),
        ("changed_beam_width", {"beam_width": 2}),
        ("changed_candidate_width", {"candidate_width": 8}),
        ("dynamic_widths", {"dynamic_beam_widths": (4, 3, 4)}),
        ("per_parent_widths", {"per_parent_beam_widths": (4, 3, 4)}),
        ("bad_trie_id", {}),
        ("two_prompts", {}),
    )
    reports = []
    for label, overrides in invalid:
        batch = await request(label)
        batch = replace_struct(batch, beam_params=replace_struct(batch.beam_params, **overrides))
        if "max_tokens" in overrides:
            (item,) = batch.items
            native = item.request
            sampling = replace_struct(native.sampling_params, max_tokens=overrides["max_tokens"])
            native = replace_struct(native, sampling_params=sampling)
            batch = replace_struct(batch, items=(replace_struct(item, request=native),))
        if label == "changed_beam_width":
            batch = replace_struct(
                batch,
                output_options=replace_struct(batch.output_options, num_return_sequences=2),
            )
        if label == "bad_trie_id":
            batch = replace_struct(batch, items=(replace_struct(batch.items[0], trie_id=1),))
        if label == "two_prompts":
            other = await request("other_prompt")
            batch = replace_struct(
                batch, items=(*batch.items, replace_struct(other.items[0], item_index=1))
            )
        result = await submit(batch)
        assert result.failure is not None and result.failure.code == ADMISSION_REJECTED_CODE, result
        if "max_tokens" in overrides:
            assert "must equal constraint_table_v1 depth" in result.failure.message, result
        assert await engine.engine_core.call_utility_async("is_gr_session_retired", batch.batch_id)
        assert not (await _idle_trace(engine))["events"]
        valid = await request(f"after_{label}")
        recovered = materialize_beam_result(await submit(valid))
        assert recovered.output is not None and recovered.failure is None, recovered
        (item,) = recovered.output.items
        assert {sequence.token_ids for sequence in item.sequences} == legal, item
        assert all(sequence.finish_reason == "length" for sequence in item.sequences)
        trace = await _idle_trace(engine)
        assert trace["events"][-1][:2] == ["retire", valid.batch_id]
        reports.append(
            {
                "case": label,
                "message": result.failure.message,
                "recovered": True,
                "graph": trace["graph"],
            }
        )
    return reports


async def _stale_receipt(serving, prompt, params):
    engine = serving.engine_client
    await engine.collective_rpc("lifecycle_probe_arm", args=("stale_receipt",))
    try:
        async with asyncio.timeout(TIMEOUT):
            async for _ in serving.beam_search(prompt, "stale_receipt", params):
                raise AssertionError("A stale Worker receipt produced a public result")
    except BeamSearchEngineError as error:
        assert error.failure.code == "worker_protocol_error", error.failure
    else:
        raise AssertionError("Expected a typed Worker protocol error")
    trace = await _idle_trace(engine)
    events = trace["events"]
    assert [event[0] for event in events][:3] == ["execute", "sample", "stale_receipt"], events
    assert events[-1][0] == "retire" and len({event[1] for event in events}) == 1, events
    return {"events": events, "graph": trace["graph"]}


def _check_graph_lifecycle(report, prompt_length, *, enabled):
    normal = report["normal"]["graph"]
    queued = report["queued_cancel"]
    active = report["active_cancel"]
    final_admission = report["admission"][-1]["graph"]
    stale = report["stale_receipt"]["graph"]
    after_stale = report["after_stale_receipt"]["graph"]
    if not enabled:
        graphs = (normal, queued["graph"], active["graph"], final_admission, stale, after_stale)
        assert all(graph == {"captured": {}, "fallback": {}} for graph in graphs), graphs
        return

    def replays(graph):
        return tuple(graph["replayed"][f"{prompt_length}:{suffix}"] for suffix in (1, 2))

    assert replays(normal) == (1, 1), normal
    assert replays(queued["graph"]) == (1, 1), queued
    assert replays(queued["recovery"]["graph"]) == (2, 2), queued
    assert replays(active["graph"]) == (3, 2), active
    assert replays(active["recovery"]["graph"]) == (4, 3), active
    first, second = replays(final_admission)
    assert replays(stale) == (first + 1, second), stale
    assert replays(after_stale) == (first + 2, second + 1), after_stale
    assert after_stale["captured"] == {str(prompt_length): [1, 2]}, after_stale
    assert after_stale["captures"] == 2 and not after_stale["fallback"], after_stale


def _check_prefill_lifecycle(report, prompt_length):
    queued = report["queued_cancel"]
    active = report["active_cancel"]
    admission = report["admission"]
    after_admission = 4 + len(admission)
    checks = [
        (report["normal"], 1),
        (queued, 1),
        (queued["recovery"], 2),
        (active, 3),
        (active["recovery"], 4),
        *((entry, count) for count, entry in enumerate(admission, start=5)),
        (report["stale_receipt"], after_admission + 1),
        (report["after_stale_receipt"], after_admission + 2),
    ]
    for entry, count in checks:
        prefill = entry["graph"]["prefill"]
        assert prefill["replays"] == count and not prefill["fallback"], prefill
    shapes = {tuple(shape[:2]) for shape in prefill["captured"]}
    assert shapes == {(prompt_length, prompt_length), (prompt_length, 1)}, prefill
    assert prefill["captures"] == 2 and not prefill["evictions"], prefill


async def _check_different_prompt_replay(report, args, model, profile, prompt, params, expected):
    replay = report["different_prompt_replay"]
    before = report["after_stale_receipt"]["graph"]
    graph = replay["graph"]
    assert graph["captures"] == before["captures"] and not graph["fallback"], graph
    length = len(prompt["prompt_token_ids"]) + int(params.begin_token is not None)
    for suffix in (1, 2):
        key = f"{length}:{suffix}"
        assert graph["replayed"][key] == before["replayed"][key] + 1, graph

    eager_profile = {**profile, "beam_graph_enabled": False, "prefill_graph_enabled": False}
    eager_args = replace(args, additional_config={"vllm_gr": {"gr": eager_profile}})
    async with build_async_engine_client_from_engine_args(eager_args) as engine:
        await engine.collective_rpc("lifecycle_probe_begin")
        eager = await _online_success(
            _serving(engine, model, report["profile"]),
            prompt,
            params,
            expected,
            "different_prompt_eager",
        )
    assert eager["paged_decode"] and not eager["graph"]["captured"], eager
    expected = dict(zip(eager["paths"], eager["scores"], strict=True))
    original = dict(zip(report["normal"]["paths"], report["normal"]["scores"], strict=True))
    assert any(abs(score - original[path]) > 0.05 for path, score in expected.items())
    errors = [
        abs(score - expected[path])
        for path, score in zip(replay["paths"], replay["scores"], strict=True)
    ]
    assert all(error <= 0.05 for error in errors), (replay, eager)
    replay["eager_score_max_abs_error"] = max(errors)
    replay["prompt_token_ids"] = prompt["prompt_token_ids"]


async def _fatal(serving, prompt, params, kind, work, processes, *, stage_index):
    engine = serving.engine_client
    marker = work / f"{kind}-fault"
    shutdown = work / f"{kind}-shutdown"
    await engine.collective_rpc(
        "lifecycle_probe_arm", args=(kind, str(marker), str(shutdown), stage_index)
    )
    try:
        async with asyncio.timeout(TIMEOUT):
            async for _ in serving.beam_search(prompt, f"fatal_{kind}", params):
                raise AssertionError("Fatal native failure produced a public result")
    except EngineDeadError:
        assert engine.errored
    else:
        raise AssertionError("Expected native EngineDeadError")
    # Native EngineCore publishes the error before its finally block frees the
    # Runner. Wait for that block before the frontend context sends SIGTERM.
    async with asyncio.timeout(TIMEOUT):
        while any(process.is_alive() for process in processes):
            await asyncio.sleep(0.01)
    assert marker.is_file() and marker.read_text()
    return {
        "fault": kind,
        "stage_index": stage_index,
        "session_id": marker.read_text(),
        "shutdown_path": shutdown,
    }


def _processes(engine):
    processes = list(engine.engine_core.resources.engine_manager.processes)
    assert len(processes) == 1
    return processes


def _stopped(processes, *, fatal):
    evidence = [
        {"pid": process.pid, "exit_code": process.exitcode, "alive": process.is_alive()}
        for process in processes
    ]
    assert all(
        not row["alive"] and row["exit_code"] is not None and (row["exit_code"] != 0) == fatal
        for row in evidence
    ), evidence
    return evidence


def _offline_recovery(options, profile, prompt, params, expected):
    original = prompt["prompt_token_ids"]
    with GRLLM(**options, shutdown_timeout=10, gr=profile) as engine:
        processes = _processes(engine.llm_engine)
        engine.collective_rpc("lifecycle_probe_begin")
        (compact,) = engine.beam_search(
            [{"prompt_token_ids": original}], params, output_mode="compact"
        )
        (full,) = engine.beam_search([{"prompt_token_ids": original}], params, output_mode="full")
        compact_paths = [sequence.token_ids for sequence in compact.sequences]
        full_paths = [tuple(sequence.tokens[len(original) :]) for sequence in full.sequences]
        assert len(compact_paths) == len(expected) and set(compact_paths) == expected
        assert full_paths == compact_paths
        assert all(sequence.tokens[: len(original)] == original for sequence in full.sequences)
        assert all(sequence.finish_reason == "length" for sequence in full.sequences)
        (trace,) = engine.collective_rpc("lifecycle_probe_trace")
        assert trace["owner_released"] and not trace["native_requests"], trace
        assert not trace["pending_sample"], trace
        assert trace["paged_decode"] == profile.get("mlu_paged_decode", False), trace
        if params.beam_width > WIDTH:
            assert trace["attention_execution"] == WIDE_EXECUTION[trace["paged_decode"]], trace
        events = trace["events"]
        assert [event[0] for event in events] == (["execute", "sample"] * 3 + ["retire"]) * 2
        assert events[6][2] != events[-1][2], events
    return {
        "paths": full_paths,
        "events": events,
        "attention_execution": trace["attention_execution"],
        "processes": _stopped(processes, fatal=False),
    }


async def run(
    model,
    work,
    *,
    case,
    decode_graph,
    prefill_graph,
    paged_decode=False,
    profile_name="qwen3",
    sid_catalog=None,
    width=WIDTH,
):
    initialize_runtime()
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    model_profile = ProbeProfile(name=profile_name, sid_catalog=sid_catalog, width=width)
    legal, artifact, digest, tokenizer_digest = fixture(tokenizer, model, work, model_profile)
    boundaries = model_profile.boundary_tokens
    params = BeamSearchParams(
        beam_width=width,
        max_tokens=3 + len(boundaries),
        temperature=0,
        ignore_eos=True,
        **boundaries,
    )
    if boundaries:
        begin_id, end_id = tokenizer.convert_tokens_to_ids([SID_BEGIN, SID_END])
        expected = {(begin_id, *path, end_id) for path in legal}
        _, prompt_ids = fixture_prompts(tokenizer, model_profile)
        alternate_text = (
            f"Video history: {SID_BEGIN}{''.join(PUBLIC_VIDEO_SIDS[1])}{SID_END}. "
            "Recommend the next video. "
        )
    else:
        expected = legal
        text = "A catalog lookup returns three successive identifiers."
        prompt_ids = (
            tokenizer.encode((text + " ") * 8)[: BLOCK_SIZE + 1]
            if prefill_graph or width > WIDTH
            else tokenizer.encode(text)
        )
        alternate_text = "The weather forecast calls for heavy rain over the weekend. "
    prompt = tokens_input(prompt_ids)
    alternate_prompt = None
    check_replay = paged_decode and decode_graph
    if check_replay or profile_name == "onerec":
        alternate_ids = tokenizer.encode(alternate_text * 8)[: len(prompt_ids)]
        assert len(alternate_ids) == len(prompt_ids)
        assert alternate_ids[:BLOCK_SIZE] != prompt_ids[:BLOCK_SIZE]
        alternate_prompt = tokens_input(alternate_ids)
    options = engine_options(model, width)
    options["worker_extension_cls"] = f"{Path(__file__).stem}.LifecycleProbeExtension"
    options["attention_config"] = {"backend": "CUSTOM"}
    profile = beam_profile(
        artifact,
        digest,
        tokenizer_digest,
        width,
        decode_graph=decode_graph,
        prefill_graph=prefill_graph,
        paged_decode=paged_decode,
    )
    args = AsyncEngineArgs(
        **options,
        shutdown_timeout=10,
        additional_config={"vllm_gr": {"gr": profile}},
    )
    report = {
        "profile": profile_name,
        "width": width,
        "artifact_digest": digest,
        "tokenizer_digest": tokenizer_digest,
        "catalog_source": model_profile.catalog_source,
        "public_max_tokens": params.max_tokens,
        "decode_graph": decode_graph,
        "prefill_graph": prefill_graph,
        "paged_decode": paged_decode,
        "prompt_token_ids": prompt_ids,
    }
    if case in ("all", "lifecycle"):
        async with build_async_engine_client_from_engine_args(args) as engine:
            processes = _processes(engine)
            serving = _serving(engine, model, profile_name)
            await engine.collective_rpc("lifecycle_probe_begin")
            report["normal"] = await _online_success(serving, prompt, params, expected, "normal")
            assert report["normal"]["paged_decode"] == paged_decode
            if width > WIDTH:
                assert report["normal"]["attention_execution"] == WIDE_EXECUTION[paged_decode]
            for waiting in (True, False):
                cancelled = await _cancel(
                    serving,
                    prompt,
                    params,
                    work,
                    waiting=waiting,
                    gate_stage=1 if decode_graph or paged_decode or width > WIDTH else 0,
                )
                label = cancelled["case"]
                cancelled["recovery"] = await _online_success(
                    serving, prompt, params, expected, f"after_{label}"
                )
                report[label] = cancelled
            report["admission"] = await _direct_admission(serving, prompt, params, legal)
            report["stale_receipt"] = await _stale_receipt(serving, prompt, params)
            report["after_stale_receipt"] = await _online_success(
                serving, prompt, params, expected, "after_stale"
            )
            if alternate_prompt is not None:
                alternate = await _online_success(
                    serving, alternate_prompt, params, expected, "different_prompt_replay"
                )
                if check_replay:
                    report["different_prompt_replay"] = alternate
                if profile_name == "onerec":
                    alternate_warm = await _online_success(
                        serving, alternate_prompt, params, expected, "alternate_warm"
                    )
                    report["concurrent"] = await _concurrent(
                        serving,
                        prompt,
                        alternate_prompt,
                        params,
                        expected,
                        (report["after_stale_receipt"], alternate_warm),
                    )
        report["normal_shutdown"] = _stopped(processes, fatal=False)
        prompt_length = len(prompt_ids) + int(params.begin_token is not None)
        _check_graph_lifecycle(report, prompt_length, enabled=decode_graph)
        if prefill_graph:
            _check_prefill_lifecycle(report, prompt_length)
        if check_replay:
            await _check_different_prompt_replay(
                report, args, model, profile, alternate_prompt, params, expected
            )
    if case == "lifecycle":
        return {"status": "passed", **report}

    if case == "all":
        faults = (
            ("execute", "paged_execute", "sample")
            if width > WIDTH and paged_decode
            else ("execute", "sample")
        )
    else:
        faults = (case,)
    for kind in faults:
        # The saturated Qwen fixture branches after its first Decode, so only
        # the second Decode enters the paged workspace.
        fault_stage = 1 if width > WIDTH else 0
        if kind == "paged_execute" and profile_name == "qwen3":
            fault_stage = 2
        async with build_async_engine_client_from_engine_args(args) as engine:
            processes = _processes(engine)
            serving = _serving(engine, model, profile_name)
            await engine.collective_rpc("lifecycle_probe_begin")
            fault = await _fatal(
                serving,
                prompt,
                params,
                kind,
                work,
                processes,
                stage_index=fault_stage,
            )
        fault["processes"] = _stopped(processes, fatal=True)
        assert fault.pop("shutdown_path").read_text() == "runner_resources_released"
        fault["runner_resources_released"] = True
        report[f"native_{kind}_error"] = fault

    report["recreated_offline"] = _offline_recovery(options, profile, prompt, params, expected)
    return {"status": "passed", **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--profile", choices=("qwen3", "onerec"), default="qwen3")
    parser.add_argument("--width", type=int, choices=(4, 32, 128), default=WIDTH)
    parser.add_argument("--sid-catalog", type=Path, help="Use this catalog for the OneRec profile")
    parser.add_argument(
        "--case", choices=("all", "lifecycle", "execute", "paged_execute", "sample"), default="all"
    )
    parser.add_argument("--decode-graph", action="store_true")
    parser.add_argument("--prefill-graph", action="store_true")
    parser.add_argument("--paged-decode", action="store_true")
    args = parser.parse_args()
    if args.prefill_graph and not args.decode_graph:
        parser.error("--prefill-graph requires --decode-graph")
    if args.sid_catalog is not None and args.profile != "onerec":
        parser.error("--sid-catalog requires --profile onerec")
    if args.width > WIDTH:
        if args.profile == "onerec" and args.sid_catalog is None:
            parser.error("OneRec --width 32/128 requires --sid-catalog")
        if args.decode_graph:
            parser.error("--width 32/128 requires eager Decode")
    if args.case == "paged_execute" and (args.width <= WIDTH or not args.paged_decode):
        parser.error("--case paged_execute tests --paged-decode with width 32/128")
    with TemporaryDirectory(prefix="mlu-beam-lifecycle-") as work:
        report = asyncio.run(
            run(
                args.model,
                Path(work),
                case=args.case,
                decode_graph=args.decode_graph,
                prefill_graph=args.prefill_graph,
                paged_decode=args.paged_decode,
                profile_name=args.profile,
                sid_catalog=args.sid_catalog,
                width=args.width,
            )
        )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
