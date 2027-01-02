# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import ast
import asyncio
import json
import signal
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import nullcontext, suppress
from enum import Enum
from functools import wraps
from itertools import pairwise
from pathlib import Path
from queue import Queue
from runpy import run_path
from threading import Event
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, call

import pytest

from tests.helpers.paths import REPO_ROOT
from tools.mlu.probe_gr_beam_lifecycle_checks import (
    check_admission_decode_replays,
    check_cancellation_recovery,
    check_cold_warm_scores,
    check_compacted_scores,
    check_online_paths,
    check_ranked_scores,
    check_replay_output,
    check_request_graph_replay,
    check_steady_replays,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _probe_functions(filename: str, names: tuple[str, ...], **scope: Any) -> dict[str, Any]:
    path = REPO_ROOT / "tools" / "mlu" / filename
    body: list[ast.stmt] = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in names
    ]
    # Exercise the probe functions with assertions enabled and no device imports.
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)  # noqa: S102
    return scope


@pytest.mark.parametrize(  # type: ignore[misc]
    ("prompt_length", "cached_tokens"), [(16, 0), (17, 16), (33, 32)]
)
def test_cold_warm_prefill_requires_a_final_query(prompt_length: int, cached_tokens: int) -> None:
    paths = [(1, 2, 3)]
    cold = {
        "paths": paths,
        "scores": [-2.0],
        "prefill": {"scheduled_tokens": prompt_length, "cached_tokens": 0},
    }
    warm = {
        "paths": paths,
        "scores": [-2.0],
        "prefill": {
            "scheduled_tokens": prompt_length - cached_tokens,
            "cached_tokens": cached_tokens,
        },
    }
    assert (
        check_cold_warm_scores(
            cold, warm, "cache boundary", prompt_length=prompt_length, block_size=16, tolerance=0.20
        )
        == 0
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    ("exit_code", "request_failed", "error_message"),
    [
        (0, False, None),
        (-signal.SIGTERM, False, None),
        (42, False, "exited with status 42"),
        (None, False, "required a forced shutdown"),
        (None, True, "original request failure"),
    ],
)
def test_http_probe_requires_clean_shutdown(
    tmp_path: Path, exit_code: int | None, request_failed: bool, error_message: str | None
) -> None:
    process = Mock()
    process.poll.return_value = None
    if exit_code is None:
        process.wait.side_effect = [subprocess.TimeoutExpired("vllm", 20), -signal.SIGKILL]
    else:
        process.wait.return_value = exit_code
    profile = SimpleNamespace(
        name="onerec", width=4, decode_graph=False, prefill_graph=False, paged_decode=False
    )
    address = Mock()
    address.getsockname.return_value = ("127.0.0.1", 10000)
    request_error = RuntimeError("original request failure")
    verify = Mock(return_value={"requests_verified": True})
    if request_failed:
        verify.side_effect = request_error
    run = _probe_functions(
        "probe_gr_beam_http.py",
        ("run", "_stop_server"),
        DEFAULT_PROFILE=profile,
        WIDTH=4,
        ROUTE="/v1/completions",
        AutoTokenizer=Mock(),
        fixture=lambda *_: (None, None, "catalog", "tokenizer"),
        engine_options=lambda *_: {"model": "test"},
        beam_profile=Mock(return_value={}),
        json=json,
        Path=Path,
        signal=signal,
        socket=SimpleNamespace(socket=lambda: nullcontext(address)),
        subprocess=SimpleNamespace(
            Popen=Mock(return_value=process),
            STDOUT=subprocess.STDOUT,
            TimeoutExpired=subprocess.TimeoutExpired,
        ),
        sys=sys,
        _wait_until_ready=Mock(),
        _verify_requests=verify,
    )["run"]
    offline = {
        "status": "passed",
        "profile": "onerec",
        "artifact_digest": "catalog",
        "tokenizer_digest": "tokenizer",
    }
    if error_message is None:
        assert run(tmp_path, tmp_path, offline, gr_cli=True)["requests_verified"]
    else:
        with pytest.raises(RuntimeError, match=error_message) as raised:
            run(tmp_path, tmp_path, offline, gr_cli=True)
        if request_failed:
            assert raised.value is request_error
            assert "forced shutdown" in raised.value.__notes__[0]
    process.terminate.assert_called_once_with()
    if exit_code is None:
        process.kill.assert_called_once_with()
        assert process.wait.call_args_list == [call(timeout=20), call(timeout=5)]
    else:
        process.kill.assert_not_called()
        process.wait.assert_called_once_with(timeout=20)


@pytest.mark.parametrize(  # type: ignore[misc]
    "failure", [None, "missing", "wrong-shape", "recapture", "fallback"]
)
def test_alternate_prompt_requires_prefill_replay_on_the_requested_shape(
    failure: str | None,
) -> None:
    cold, cached = "17:17:cold", "17:1:cached"
    prefill = {
        "captures": 2,
        "evictions": 0,
        "fallback": {},
        "replays": 8,
        "replayed": {cold: 2, cached: 6},
    }
    before = {
        "captures": 2,
        "fallback": {},
        "replayed": {"17:1": 8, "17:2": 8},
        "prefill": prefill,
    }
    after_prefill = {**prefill, "replays": 9, "replayed": {cold: 3, cached: 6}}
    if failure == "missing":
        after_prefill = prefill
    elif failure == "wrong-shape":
        after_prefill["replayed"] = {cold: 2, cached: 7}
    elif failure == "recapture":
        after_prefill["captures"] = 3
    elif failure == "fallback":
        after_prefill["fallback"] = {"changed_metadata": 1}
    replay = {
        "graph": {
            **before,
            "replayed": {"17:1": 9, "17:2": 9},
            "prefill": after_prefill,
        },
        "prefill": {"scheduled_tokens": 17, "cached_tokens": 0},
    }
    if failure:
        with pytest.raises(AssertionError):
            check_request_graph_replay(before, replay, prefill_graph=True)
    else:
        check_request_graph_replay(before, replay, prefill_graph=True)
        assert replay["prefill_graph_replay_shape"] == cold


@pytest.mark.parametrize("paged_decode", [False, True])  # type: ignore[misc]
def test_alternate_prompt_rejects_reordered_paths_even_within_score_tolerance(
    paged_decode: bool,
) -> None:
    eager = {
        "paths": [(1,), (2,)],
        "scores": [-1.0, -1.02],
        "paged_decode": paged_decode,
        "graph": {"captured": {}, "fallback": {}},
        "prefill": {"scheduled_tokens": 17, "cached_tokens": 0},
    }
    replay: dict[str, Any] = {**eager, "scores": [-0.99, -1.01]}
    check_replay_output(replay, eager, paged_decode=paged_decode)
    assert 0 < replay["eager_score_max_abs_error"] < 0.05
    with pytest.raises(AssertionError):
        check_replay_output({**replay, "paths": [(2,), (1,)]}, eager, paged_decode=paged_decode)


@pytest.mark.parametrize("result_width", [None, 1, 2])  # type: ignore[misc]
def test_lifecycle_allows_one_legal_path(result_width: int | None) -> None:
    check_online_paths([(1, 2, 3)], {(1, 2, 3)}, result_width, "one SID")


@pytest.mark.parametrize("failure", [None, "order", "nonfinite", "score", "cold"])  # type: ignore[misc]
def test_cancel_recovery_matches_uncancelled_warm_prompt(failure: str | None) -> None:
    warm: dict[str, Any] = {
        "paths": [(1,), (2,)],
        "scores": [-1.0, -2.0],
        "prefill": {"scheduled_tokens": 1, "cached_tokens": 16},
        "paged_decode": True,
    }
    recovery = {**warm, "scores": [-1.01, -2.0]}
    if failure == "order":
        recovery["paths"] = [(2,), (1,)]
    elif failure == "nonfinite":
        recovery["scores"] = [float("nan"), -2.0]
    elif failure == "score":
        recovery["scores"] = [-1.1, -2.0]
    elif failure == "cold":
        recovery["prefill"] = {"scheduled_tokens": 17, "cached_tokens": 0}
    if failure:
        with pytest.raises(AssertionError, match="after_active_cancel"):
            check_cancellation_recovery(recovery, warm, "after_active_cancel")
    else:
        assert check_cancellation_recovery(recovery, warm, "after_active_cancel") < 0.05


def test_compaction_checks_scores_even_when_eager_and_graph_make_same_error() -> None:
    full = {"paths": [(1,), (2,), (3,)], "scores": [-1.0, -2.0, -3.0], "prefill": {}}
    compact = {"paths": [(1,), (2,)], "scores": [-1.01, -2.02], "prefill": {}}
    assert check_compacted_scores(compact, full, 2, "top-2") < 0.05
    wrong = {**compact, "scores": [-101.0, -102.0]}
    with pytest.raises(AssertionError, match="top-2"):
        check_compacted_scores(wrong, full, 2, "top-2")


def test_admission_checks_each_decode_step_in_every_recovery() -> None:
    before = {"replayed": {"17:1": 5, "17:2": 4}}
    first_replays = {"17:1": 6, "17:2": 5}
    admission = [
        {"case": "first rejection", "graph": {"replayed": first_replays}},
        {"case": "last rejection", "graph": {"replayed": {"17:1": 7, "17:2": 6}}},
    ]
    assert check_admission_decode_replays(before, admission, 17) == (7, 6)
    first_replays["17:2"] = 4
    with pytest.raises(AssertionError, match="first rejection"):
        check_admission_decode_replays(before, admission, 17)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("one_rec", "failure"),
    [(True, None), (False, None), (True, "rank"), (True, "score")],
    ids=("onerec-boundaries", "qwen-paths", "rank-swap", "score-shift"),
)
def test_direct_admission_checks_first_recovery_against_warm_control(
    one_rec: bool, failure: str | None
) -> None:
    paths = [(1, 2, 3), (4, 5, 6)]
    warm = {"paths": [(70, *path, 71) for path in paths] if one_rec else paths, "scores": [-1, -2]}
    last_batch_id = ""

    async def request(_: Any, online: tuple[Any, str, Any]) -> Any:
        _, label, params = online
        sampling = SimpleNamespace(max_tokens=params.max_tokens)
        item = SimpleNamespace(
            trie_id=0, item_index=0, request=SimpleNamespace(sampling_params=sampling)
        )
        return SimpleNamespace(
            batch_id=label, items=(item,), beam_params=params, output_options=SimpleNamespace()
        )

    async def wait(batch_id: str, _: Any) -> Any:
        nonlocal last_batch_id
        last_batch_id = batch_id
        if not batch_id.startswith("after_"):
            return SimpleNamespace(
                failure=SimpleNamespace(
                    code="rejected", message="must equal constraint_table_v1 depth"
                )
            )
        ranked = paths.copy()
        offset = 0
        if batch_id == "after_dynamic_widths":
            if failure == "rank":
                ranked.reverse()
            if failure == "score":
                offset = 20
        sequences = [
            SimpleNamespace(
                token_ids=path, cumulative_logprob=-1 - i - offset, finish_reason="length"
            )
            for i, path in enumerate(ranked)
        ]
        return SimpleNamespace(
            output=SimpleNamespace(items=(SimpleNamespace(sequences=sequences),)), failure=None
        )

    async def idle(_: Any) -> dict[str, Any]:
        events = [["retire", last_batch_id]] if last_batch_id.startswith("after_") else []
        return {"events": events, "graph": {}}

    engine = SimpleNamespace(
        submit_gr_session=AsyncMock(),
        wait_gr_session=wait,
        engine_core=SimpleNamespace(call_utility_async=AsyncMock(return_value=True)),
    )
    direct_admission = _probe_functions(
        "probe_gr_beam_lifecycle.py",
        ("_direct_admission",),
        BeamSearchInputProcessor=lambda _: SimpleNamespace(process_online_inputs=request),
        OnlineBeamSearchRequest=lambda *args: args,
        replace_struct=lambda value, **changes: SimpleNamespace(**{**vars(value), **changes}),
        materialize_beam_result=lambda value: value,
        check_ranked_scores=check_ranked_scores,
        asyncio=asyncio,
        TIMEOUT=30,
        ADMISSION_REJECTED_CODE="rejected",
        _idle_trace=idle,
    )["_direct_admission"]
    serving = SimpleNamespace(engine_client=engine)
    params = SimpleNamespace(begin_token="sid_begin" if one_rec else None, max_tokens=3)
    if failure is None:
        report = asyncio.run(direct_admission(serving, {}, params, warm))
        assert len(report) == 8
        assert all(
            entry["recovered"] and entry["warm_score_max_abs_error"] == 0 for entry in report
        )
    else:
        with pytest.raises(AssertionError, match="after_dynamic_widths"):
            asyncio.run(direct_admission(serving, {}, params, warm))
        assert last_batch_id == "after_dynamic_widths"


@pytest.mark.parametrize("fallback", [False, True])  # type: ignore[misc]
def test_concurrent_pair_requires_two_cached_prefills_and_both_decode_steps(fallback: bool) -> None:
    shared = {"captures": 2, "evictions": 0, "fallback": {}}
    before_prefill = {**shared, "replays": 8, "replayed": {"17:17:cold": 2, "17:1:cached": 6}}
    before = {**shared, "replayed": {"17:1": 8, "17:2": 8}, "prefill": before_prefill}
    after = {
        **shared,
        "replayed": {"17:1": 10, "17:2": 10},
        "prefill": {**shared, "replays": 10, "replayed": {"17:17:cold": 2, "17:1:cached": 8}},
    }
    prefills = [{"scheduled_tokens": 1, "cached_tokens": 16}] * 2
    if fallback:
        after["prefill"] = {**before_prefill, "fallback": {"changed_metadata": 2}}
        with pytest.raises(AssertionError, match="changed_metadata"):
            check_steady_replays(before, after, prefills, prefill_graph=True)
    else:
        assert check_steady_replays(before, after, prefills, prefill_graph=True) == ["17:1:cached"]


@pytest.mark.parametrize("failure", [None, "rank", "score"])  # type: ignore[misc]
def test_native_reference_checks_every_page_boundary_prompt(failure: str | None) -> None:
    first, second = (101, 102, 103), (104, 105, 106)
    start, end = 200, 201
    scores = {
        15: {first: -1.0, second: -1.01},
        16: {second: -3.0, first: -3.01},
        17: {first: -5.0, second: -5.01},
    }
    native = Mock(return_value={length: (values, []) for length, values in scores.items()})
    check = _probe_functions(
        "probe_gr_beam.py",
        ("_compare_scores", "_compare_native_prompts"),
        native_scores=native,
        pairwise=pairwise,
        BLOCK_SIZE=16,
    )["_compare_native_prompts"]
    cases = (("below_boundary", 15), ("at_boundary", 16), ("cold", 17), ("cached", 17))
    records: list[dict[str, Any]] = [
        {
            "case": case,
            "prompt_token_ids": [length] * (length - 1),
            "sequences": [(start, *path, end) for path in scores[length]],
            "scores": list(scores[length].values()),
        }
        for case, length in cases
    ]
    if failure == "rank":
        records[0]["sequences"].reverse()
    elif failure == "score":
        records[1]["scores"] = [-3.5, -3.51]
    if failure:
        case = "below_boundary" if failure == "rank" else "at_boundary"
        with pytest.raises(AssertionError, match=case):
            check("test", (first, second), records, (start, end), tolerance=0.2, exact_rank=True)
    else:
        reference, audits = check(
            "test", (first, second), records, (start, end), tolerance=0.2, exact_rank=True
        )
        assert set(reference["page_boundary"]) == {15, 16}
        assert [(audit["case"], audit["effective_prompt_length"]) for audit in audits] == list(
            cases
        )
    native.assert_called_once_with(
        "test", {length: [length] * (length - 1) + [start] for length in scores}, (first, second)
    )


def test_active_cancellation_observes_live_gr_socket_and_recovers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class RequestType(Enum):
        ADD = b"add"
        ABORT = b"abort"
        UTILITY = b"utility"

    socket = Mock()
    poller = Mock()
    poller.poll.return_value = [(socket, 1)]
    vendor_socket_handler = Mock()
    core_stop = Event()

    def receive_abort(**kwargs: Any) -> tuple[SimpleNamespace, list[str]]:
        core_stop.set()
        return SimpleNamespace(buffer=RequestType.ABORT.value), ["active_cancel"]

    socket.recv_multipart.side_effect = receive_abort
    modules: dict[str, dict[str, Any]] = {
        "vllm.v1.engine": {"EngineCoreRequestType": RequestType, "EngineCoreRequest": object},
        "vllm.exceptions": {"VLLMValidationError": ValueError},
        "vllm.multimodal.cache": {"MultiModalCacheMissError": KeyError},
        "vllm.utils.network_utils": {"make_zmq_socket": Mock(return_value=nullcontext(socket))},
        "vllm.v1.fault_tolerance.engine_core_sentinel": {"FT_UTILITY_METHOD": "ft"},
        # Match the test enum even when a protocol test has already imported wire.
        "vllm_gr.v1.engine.wire": {"decode_request_type": RequestType},
        "vllm_gr.v1.engine.codec": {
            "build_engine_core_decoders": Mock(),
            "decode_engine_core_payload": lambda _decoders, _request_type, frames: frames[0],
        },
        "vllm_gr.v1.attention.backends.beam_attn_mlu": {
            "MLUPagedBeamKVPool": type("Paged", (), {})
        },
        "zmq": {"Context": nullcontext, "Poller": lambda: poller, "DEALER": 5, "POLLIN": 1},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    gr_socket_handler = run_path(str(REPO_ROOT / "vllm_gr/v1/engine/core_socket.py"))[
        "process_input_sockets"
    ]

    class NativeCore:
        process_input_sockets = vendor_socket_handler

    class GRCore(NativeCore):
        aborts_queue: Queue[list[str]]
        input_queue: Queue[tuple[RequestType, list[str]]]
        process_input_sockets = gr_socket_handler
        _gr_stop_input = core_stop
        tensor_ipc_receiver = None
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(enable_prompt_embeds=False),
            parallel_config=SimpleNamespace(distributed_executor_backend="uni"),
        )

        def _bind_gr_runtime(self) -> None:
            pass

        def _make_ready_response(self) -> list[str]:
            return []

    for name, class_name, core_type in (
        ("vllm.v1.engine.core", "EngineCoreProc", NativeCore),
        ("vllm_gr.v1.engine.core_proc", "GREngineCoreProc", GRCore),
    ):
        module = ModuleType(name)
        setattr(module, class_name, core_type)
        monkeypatch.setitem(sys.modules, name, module)

    scope = _probe_functions(
        "probe_gr_beam_lifecycle.py",
        (
            "LifecycleProbeExtension",
            "_cancel",
            "_idle_trace",
            "_online_result",
            "_check_completed_trace",
            "_online_success",
        ),
        asyncio=asyncio,
        suppress=suppress,
        Event=Event,
        Path=Path,
        wraps=wraps,
        TIMEOUT=3,
        GR_WORKER_RESULT_ATTR="sample_receipts",
        GR_RETIRE_RESULT_ATTR="retire_receipt",
        check_online_paths=check_online_paths,
    )

    def execute(_scheduled: Any, stage: SimpleNamespace) -> None:
        runner._gr_owner = SimpleNamespace(last_stage=stage)

    def retire(label: str) -> SimpleNamespace:
        runner._gr_owner = None
        receipt = SimpleNamespace(session_id=label, owner_generation=1, released=True)
        return SimpleNamespace(retire_receipt=receipt)

    runner = SimpleNamespace(
        _gr_owner=None,
        _gr_pending_stage_sample=False,
        _gr_attention_execution=None,
        req_states=SimpleNamespace(req_id_to_index={}),
        gr_graph_status=dict,
        execute_gr_stage=execute,
        sample_gr_stage=lambda stage: SimpleNamespace(sample_receipts={stage.session_id: stage}),
        retire_gr_stage=retire,
        shutdown=Mock(),
    )
    worker = scope["LifecycleProbeExtension"]()
    worker.model_runner = runner
    core = GRCore()
    original_bind = GRCore._bind_gr_runtime
    worker.init_worker_extension()
    core.aborts_queue = Queue()
    core.input_queue = Queue()
    core._bind_gr_runtime()
    assert GRCore._bind_gr_runtime is original_bind
    assert GRCore.process_input_sockets is gr_socket_handler
    worker.lifecycle_probe_begin()

    states: dict[str, object] = {}

    async def worker_rpc(name: str, args: tuple[Any, ...] = ()) -> tuple[Any]:
        return (getattr(worker, name)(*args),)

    async def beam_stream(prompt: Any, label: str, params: Any) -> AsyncIterator[Any]:
        states[label] = object()
        scheduled = SimpleNamespace(num_scheduled_tokens={"request": 17})
        try:
            for index in range(3):
                stage = SimpleNamespace(
                    session_id=label,
                    owner_generation=1,
                    stage_index=index,
                    request_ids=("request",),
                    num_prompt_tokens=17,
                )
                if label == "active_cancel" and index == 1:
                    stage_task = asyncio.create_task(
                        asyncio.to_thread(runner.execute_gr_stage, scheduled, stage)
                    )
                    try:
                        await asyncio.shield(stage_task)
                    finally:
                        core.process_input_sockets(["probe"], None, b"probe", Event())
                        await stage_task
                        assert core.aborts_queue.get_nowait() == [label]
                        assert core.input_queue.get_nowait() == (RequestType.ABORT, [label])
                else:
                    runner.execute_gr_stage(scheduled, stage)
                runner.sample_gr_stage(stage)
            yield SimpleNamespace(
                finished=True,
                request_id=label,
                outputs=[
                    SimpleNamespace(
                        token_ids=(1, 2, 3), cumulative_logprob=-1, finish_reason="length"
                    )
                ],
            )
        finally:
            runner.retire_gr_stage(label)
            del states[label]

    engine = SimpleNamespace(
        collective_rpc=worker_rpc,
        output_processor=SimpleNamespace(
            request_states=states, external_req_ids={}, has_unfinished_requests=lambda: bool(states)
        ),
        engine_core=SimpleNamespace(
            call_utility_async=AsyncMock(side_effect=lambda _method, label: label not in states)
        ),
    )
    serving = SimpleNamespace(engine_client=engine, beam_search=beam_stream)
    params = SimpleNamespace(result_width=None)

    async def probe() -> None:
        cancelled = await scope["_cancel"](
            serving, {}, params, tmp_path, waiting=False, gate_stage=1
        )
        assert [event[0] for event in cancelled["events"]] == [
            "execute",
            "sample",
            "execute",
            "abort_enqueued",
            "retire",
        ]
        recovered = await scope["_online_success"](serving, {}, params, {(1, 2, 3)}, "recovery")
        assert recovered["paths"] == [(1, 2, 3)]
        assert recovered["events"][-1][:2] == ["retire", "recovery"]

    asyncio.run(probe())
    vendor_socket_handler.assert_not_called()
