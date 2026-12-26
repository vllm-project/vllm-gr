# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def profiler(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    def stub(name: str, **attributes: object) -> None:
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    stub("torch", mlu=Mock())
    stub("transformers", AutoTokenizer=Mock())
    stub(
        "probe_gr_beam",
        WIDTH=4,
        ProbeProfile=SimpleNamespace,
        beam_profile=Mock(return_value={}),
        engine_options=Mock(return_value={}),
        fixture=Mock(return_value=({(1,), (2,), (3,), (4,)}, None, "catalog", "tokenizer")),
        fixture_prompts=Mock(return_value=(None, [5, 6])),
    )
    stub("vllm_gr.entrypoints.gr", GRLLM=Mock())
    stub("vllm_gr.constraints.versioned_table", current_backend=lambda backend: backend)
    stub("vllm_gr.sampling_params", BeamSearchParams=SimpleNamespace)
    path = REPO_ROOT / "tools/mlu/profile_gr_beam.py"
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    # Compile the profiler with Python -O semantics while keeping pytest assertions enabled.
    exec(compile(path.read_text(), str(path), "exec", optimize=1), vars(module))  # noqa: S102
    return module


@pytest.mark.parametrize("recaptured_prefill", [False, True])  # type: ignore[misc]
def test_profile_graph_counts_exclude_warmup(
    profiler: ModuleType, recaptured_prefill: bool
) -> None:
    captured = {"16": [1, 2]}
    prefill_captured = [[16, 16, "cold"]]
    prefill_before = {
        "captured": prefill_captured,
        "captures": 1,
        "evictions": 0,
        "replays": 2,
        "replayed": {"16:16:cold": 2},
        "fallback": {"unsupported": 1},
    }
    before = {
        "captured": captured,
        "captures": 2,
        "evictions": 0,
        "replays": 4,
        "replayed": {"16:1": 2, "16:2": 2},
        "fallback": {},
        "prefill": prefill_before,
    }
    after = {
        **before,
        "replays": 10,
        "replayed": {"16:1": 5, "16:2": 5},
        "prefill": {
            **prefill_before,
            "replays": 5,
            "replayed": {"16:16:cold": 2 if recaptured_prefill else 5},
            "captures": 2 if recaptured_prefill else 1,
            "evictions": int(recaptured_prefill),
            "fallback": {"unsupported": 1, "other": 2},
        },
    }
    measured_prefill = {"16:16:cold": 3}
    prefill_graph = Mock()
    prefill_graph.finish_replay_measurement.return_value = measured_prefill
    runner = SimpleNamespace(
        _gr_prefill_graph=prefill_graph,
        device="mlu:0",
        gr_graph_status=Mock(side_effect=(before, after)),
        _prefill_logits=Mock(),
        _gr_attention_execution=SimpleNamespace(device_bytes=2048),
        constraint_backend=SimpleNamespace(info=SimpleNamespace(device_memory_bytes=128)),
    )
    extension = profiler.PerformanceProbeExtension()
    extension.model_runner = runner
    extension.start_measurement(instrument_device=False)
    assert extension.read_measurement()["graphs"] == {
        "captured": captured,
        "captures": 0,
        "replays": 6,
        "evictions": 0,
        "replayed": {"16:1": 3, "16:2": 3},
        "fallback": {},
        "prefill": {
            "captured": prefill_captured,
            "captures": int(recaptured_prefill),
            "replays": 3,
            "evictions": int(recaptured_prefill),
            "replayed": measured_prefill,
            "fallback": {"other": 2},
        },
    }
    prefill_graph.start_replay_measurement.assert_called_once_with()
    prefill_graph.finish_replay_measurement.assert_called_once_with()


@pytest.mark.parametrize("changed_trace_ranking", [False, True])  # type: ignore[misc]
def test_profile_traces_and_checks_ranking_under_python_optimization(
    profiler: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed_trace_ranking: bool,
) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    trace = tmp_path / "runtime.json"
    scenario = profiler.ProbeProfile(
        name="qwen3", boundary_tokens={}, paged_decode=False, decode_graph=True, prefill_graph=True
    )
    sequences = [SimpleNamespace(token_ids=(i,), finish_reason="length") for i in range(1, 5)]
    result = (SimpleNamespace(sequences=sequences),)
    traced = (
        (SimpleNamespace(sequences=list(reversed(sequences))),) if changed_trace_ranking else result
    )
    engine = Mock()
    engine.beam_search.side_effect = [result] * 5 + [traced]
    engine.collective_rpc.side_effect = [None, ({"prefill_tokens": [1, 1]},), None, None]
    monkeypatch.setattr(profiler, "GRLLM", lambda **kwargs: nullcontext(engine))
    monkeypatch.setattr(profiler.metadata, "version", lambda name: "test")

    def run() -> dict[str, Any]:
        report: dict[str, Any] = profiler.run(
            tmp_path,
            tmp_path,
            iterations=2,
            cache="warm",
            instrument_device=False,
            profile=scenario,
            trace_output=trace,
        )
        return report

    if changed_trace_ranking:
        with pytest.raises(RuntimeError, match="Traced Beam request changed the warmup ranking"):
            run()
    else:
        report = run()
        assert report["status"] == "passed"
        assert len(report["request_ms"]) == 2
    assert engine.beam_search.call_count == 6
    assert engine.collective_rpc.call_args_list == [
        call("start_measurement", args=(False,)),
        call("read_measurement"),
        call("start_runtime_trace"),
        call("stop_runtime_trace", args=(str(trace),)),
    ]
