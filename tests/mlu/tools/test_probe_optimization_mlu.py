# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import argparse
import ast
import asyncio
import sys
from collections import defaultdict
from contextlib import nullcontext, suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, call

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _optimized_functions(filename: str, names: tuple[str, ...], **scope: Any) -> dict[str, Any]:
    path = REPO_ROOT / "tools/mlu" / filename
    body: list[ast.stmt] = [
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names
    ]
    # Test the real probe functions without importing the accelerator runtime.
    code = compile(ast.Module(body=body, type_ignores=[]), str(path), "exec", optimize=1)
    exec(code, scope)  # noqa: S102
    return scope


@pytest.mark.parametrize(  # type: ignore[misc]
    ("filename", "args"),
    [
        ("probe_qwen_matched_precision.py", ["--width", "32"]),
        ("probe_gr_beam_lifecycle.py", []),
        ("probe_gr_beam.py", []),
        ("probe_gr_beam_http.py", ["--offline-report", "unused.json"]),
    ],
)
def test_standalone_probe_rejects_python_optimization(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    filename: str,
    args: list[str],
) -> None:
    monkeypatch.setattr(sys, "argv", [filename, "--model", "unused", *args])
    resolve_profile = Mock()
    temporary_directory = Mock()
    main = _optimized_functions(
        filename,
        ("main",),
        argparse=argparse,
        Path=Path,
        add_profile_arguments=Mock(),
        resolve_profile=resolve_profile,
        TemporaryDirectory=temporary_directory,
    )["main"]
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == 2
    assert "Run without Python optimization" in capsys.readouterr().err
    resolve_profile.assert_not_called()
    temporary_directory.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("reset_ok", "actual_hits", "error"),
    [
        (True, None, None),
        (False, None, "Native prefix cache reset failed"),
        (True, 16, "used 16 cached tokens, expected 0"),
        (True, 0, "used 0 cached tokens, expected 16"),
    ],
)
def test_qwen_native_cache_matches_each_prefix_under_python_optimization(
    tmp_path: Path, reset_ok: bool, actual_hits: int | None, error: str | None
) -> None:
    cached = False

    def reset() -> bool:
        nonlocal cached
        cached = False
        return reset_ok

    def generate(*args: Any, **kwargs: Any) -> tuple[SimpleNamespace]:
        nonlocal cached
        hits = actual_hits if actual_hits is not None else 16 if cached else 0
        cached = True
        return (SimpleNamespace(num_cached_tokens=hits),)

    engine = Mock()
    engine.reset_prefix_cache.side_effect = reset
    engine.generate.side_effect = generate
    engine.collective_rpc.return_value = ([],)
    native_cases = _optimized_functions(
        "probe_qwen_matched_precision.py",
        ("_children", "native_cases"),
        LLM=Mock(return_value=engine),
        SamplingParams=SimpleNamespace,
        engine_options=lambda *args: {},
        defaultdict=defaultdict,
        BLOCK_SIZE=16,
        _MODES=("cold", "cached"),
        _STAGES=3,
    )["native_cases"]
    args = (tmp_path, 32, list(range(17)), [(1, 2, 3), (4, 5, 6)], 8, "worker")
    if error is not None:
        with pytest.raises(RuntimeError, match=error):
            native_cases(*args)
        assert engine.reset_prefix_cache.call_count == 1
        if not reset_ok:
            engine.generate.assert_not_called()
    else:
        observed = native_cases(*args)
        prefixes = [(), (1,), (1, 2), (4,), (4, 5)]
        assert engine.reset_prefix_cache.call_count == len(prefixes)
        assert observed["cold"]["prefill"] == [
            {"prefix": prefix, "cached_tokens": 0} for prefix in prefixes
        ]
        assert observed["cached"]["prefill"] == [
            {"prefix": prefix, "cached_tokens": 16} for prefix in prefixes
        ]
    engine.llm_engine.engine_core.shutdown.assert_called_once_with(timeout=20)


def test_qwen_gr_rejects_unmatched_cache_mode_under_python_optimization(tmp_path: Path) -> None:
    engine = Mock()
    engine.collective_rpc.return_value = ([],)
    success = Mock(
        side_effect=(
            {"trace": {"prefill_cached_tokens": [0]}},
            {"trace": {"prefill_cached_tokens": [0]}},
        )
    )
    gr_cases = _optimized_functions(
        "probe_qwen_matched_precision.py",
        ("gr_cases",),
        GRLLM=lambda **kwargs: nullcontext(engine),
        engine_options=lambda *args: {},
        _success=success,
        BLOCK_SIZE=16,
        _MODES=("cold", "cached"),
    )["gr_cases"]
    with pytest.raises(RuntimeError, match=r"GR cached scoring used \[0\].*expected \[16\]"):
        gr_cases(tmp_path, SimpleNamespace(width=32), [0], [(1, 2, 3)], 8, "worker", {})


@pytest.mark.parametrize("retired", [True, False])  # type: ignore[misc]
def test_queued_beam_cancels_and_retires_under_python_optimization(
    tmp_path: Path, retired: bool
) -> None:
    cancel = _optimized_functions(
        "probe_gr_beam_lifecycle.py",
        ("_cancel", "_idle_trace"),
        asyncio=asyncio,
        suppress=suppress,
        TIMEOUT=0.5,
    )["_cancel"]
    session = "queued-session"
    states: dict[str, object] = {}
    trace = {
        "events": [],
        "owner_released": True,
        "native_requests": [],
        "pending_sample": False,
        "graph": {"captured": {}, "fallback": {}},
    }
    pause = AsyncMock()
    resume = AsyncMock()
    query_retired = AsyncMock(side_effect=lambda *args: retired and session not in states)
    processor = SimpleNamespace(
        request_states=states, has_unfinished_requests=lambda: bool(states), external_req_ids={}
    )
    engine = SimpleNamespace(
        pause_generation=pause,
        resume_generation=resume,
        engine_core=SimpleNamespace(call_utility_async=query_retired),
        output_processor=processor,
        collective_rpc=AsyncMock(return_value=(trace,)),
    )

    async def queued_stream(*args: Any) -> Any:
        assert pause.await_count == 1
        states[session] = object()
        try:
            yield await asyncio.Future()
        finally:
            assert not resume.await_count
            del states[session]

    serving = SimpleNamespace(engine_client=engine, beam_search=queued_stream)

    def run() -> dict[str, Any]:
        return asyncio.run(cancel(serving, {}, None, tmp_path, waiting=True, gate_stage=0))

    if retired:
        assert run() == {
            "case": "queued_cancel",
            "session_id": session,
            "events": [],
            "graph": trace["graph"],
        }
    else:
        with pytest.raises(
            RuntimeError, match="Cancelled Beam session queued-session did not retire"
        ):
            run()
    pause.assert_awaited_once_with(mode="keep", clear_cache=False)
    resume.assert_awaited_once_with()
    assert query_retired.await_args_list == [call("is_gr_session_retired", session)] * 2
    assert not states
