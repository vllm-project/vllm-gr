# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Host regressions for nightly selection, measurement and process failures."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.e2e import run_offline_benchmark_npu as driver
from tests.e2e import test_npu_offline_benchmark as benchmark
from tests.e2e.npu_offline_scenarios import (
    DEFAULT_SCENARIO_SPECS,
    parse_scenario_spec,
    scenario_slug,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize(
    "spec",
    ["1:128", "3:128:128", "1:0:128", "1:128:1", "\uff11:128:128", "1:+2:128", "1:128:128:4"],
)
def test_invalid_specs(spec: str) -> None:
    with pytest.raises(ValueError):
        parse_scenario_spec(spec)


def test_matrix_shards_and_explicit_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NPU_BENCHMARK_SPECS", raising=False)
    monkeypatch.delenv("NPU_BENCHMARK_BATCH_SIZE", raising=False)
    assert len(set(benchmark._selected_specs())) == 30
    combined: list[str] = []
    for batch in (1, 2, 4):
        monkeypatch.setenv("NPU_BENCHMARK_BATCH_SIZE", str(batch))
        shard = benchmark._selected_specs()
        assert len(shard) == 10
        assert all(parse_scenario_spec(spec)["batch"] == batch for spec in shard)
        combined.extend(shard)
    assert combined == list(DEFAULT_SCENARIO_SPECS)
    monkeypatch.setenv("NPU_BENCHMARK_SPECS", " 1:128:128 1:128:128 ")
    assert benchmark._selected_specs() == ["1:128:128"]
    assert scenario_slug(" 1:128:128 ") == "b1-bw128-in128"
    monkeypatch.delenv("NPU_BENCHMARK_SPECS")
    monkeypatch.setenv("NPU_BENCHMARK_BATCH_SIZE", "3")
    with pytest.raises(ValueError):
        benchmark._selected_specs()


@pytest.mark.parametrize("spec", DEFAULT_SCENARIO_SPECS)
def test_cli_matches_benchmark(spec: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NPU_BENCHMARK_DIAGNOSTIC_BATCHES", raising=False)
    output, triples = tmp_path / "result.json", tmp_path / "triples.json"
    argv = benchmark._scenario_argv(output=output, model="model", triples=triples, spec=spec)
    run = Mock(
        return_value={"distributions": {"e2e_ms_miss": {"p50": 1}, "e2e_ms_hit": {"p50": 2}}}
    )
    monkeypatch.setattr(driver, "run_scenario", run)
    monkeypatch.setattr(sys, "argv", argv[2:])
    assert driver.main() == 0
    args = run.call_args.args[0]
    parsed = parse_scenario_spec(spec)
    assert (args.batch_size, args.beam_width, args.input_length) == (
        parsed["batch"],
        parsed["beam"],
        parsed["input"],
    )
    assert args.catalog == triples
    assert args.diagnostic_prompts == 10
    assert args.constraint_artifact == triples.parent / "constraint-table-v1.safetensors"


@pytest.mark.parametrize(
    "extra",
    [
        ["--beam-width", "0"],
        ["--max-model-len", "128"],
        ["--num-prompts", "3", "--batch-size", "2"],
    ],
)
def test_cli_rejects_before_engine(
    extra: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = benchmark._scenario_argv(
        output=tmp_path / "out", model="model", triples=tmp_path / "triples", spec="1:128:128"
    )
    run = Mock()
    monkeypatch.setattr(driver, "run_scenario", run)
    monkeypatch.setattr(sys, "argv", argv[2:] + extra)
    with pytest.raises(SystemExit) as error:
        driver.main()
    assert error.value.code == 2
    run.assert_not_called()


@pytest.mark.parametrize("failure", ["exit", "timeout", "invalid-json"])
def test_failed_child_removes_artifact(
    failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "out.json"
    output.write_text('{"stale": true}')
    process = Mock(pid=1234)
    process.__enter__ = Mock(return_value=process)
    process.__exit__ = Mock(return_value=False)

    def wait(**kwargs: Any) -> int:
        if not kwargs:
            return 0
        assert not output.exists()
        output.write_text("[]")  # A failed driver may have written a partial artifact.
        if failure == "timeout":
            raise subprocess.TimeoutExpired("driver", 1)
        return 1 if failure == "exit" else 0

    process.wait.side_effect = wait
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=process))
    kill = Mock()
    monkeypatch.setattr(os, "killpg", kill, raising=False)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(os, "name", "posix")
    with pytest.raises((RuntimeError, subprocess.TimeoutExpired, ValueError)):
        benchmark._run_scenario(
            output=output, model="model", triples=tmp_path / "triples", spec="1:128:128"
        )
    assert not output.exists()
    kill.assert_called_once_with(1234, 9)


def test_source_subject(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUILDKITE_MESSAGE", "subject\n\nbody")
    assert benchmark._source()["git_subject"] == "subject"
    monkeypatch.setenv("BUILDKITE_MESSAGE", "")
    assert benchmark._source()["git_subject"] == ""


def test_preparation_failure_clears_old_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(benchmark, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setenv("NPU_BENCHMARK_SPECS", "1:128:128")
    output = tmp_path / "b1-bw128-in128" / "vllm-gr-npu-e2e.json"
    output.parent.mkdir()
    output.write_text('{"old": true}')
    monkeypatch.setattr(
        benchmark, "_provision_catalog_triples", Mock(side_effect=RuntimeError("download failed"))
    )
    with pytest.raises(RuntimeError, match="download failed"):
        benchmark._run_matrix("model", tmp_path)
    assert not output.exists()


def test_distribution_mean() -> None:
    assert driver.distribution_ms([1.0, 3.0])["mean"] == 2.0


def test_constraint_artifact_reuse_and_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compiler = Mock()
    save = Mock(return_value="sha256:artifact")
    load = Mock()
    modules: dict[str, dict[str, Any]] = {
        "vllm_gr.constraints.artifact": {
            "save_constraint_table_artifact": save,
            "load_constraint_table_artifact": load,
        },
        "vllm_gr.constraints.artifact_compiler": {"ConstraintTableArtifactCompiler": compiler},
        "vllm_gr.constraints.json_compiler": {"compile_relations_json": lambda rows: rows},
        "vllm_gr.constraints.tokenizer_digest": {
            "compute_tokenizer_digest": lambda tokenizer: "sha256:tokenizer"
        },
    }
    for name, members in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**members))
    catalog, artifact = tmp_path / "triples.json", tmp_path / "table.safetensors"
    catalog.write_text('{"triples": [{"a": "a", "b": "b", "c": "c"}]}')

    def build() -> tuple[dict[str, Any], dict[str, str]]:
        return driver.build_v1_constraint_config(
            catalog=catalog,
            tokenizer=None,
            model_config=SimpleNamespace(vocab_size=100),
            artifact=artifact,
            beam_width=128,
            candidate_width=128,
            max_decode_steps=3,
            batch_size=1,
            execution="graph",
            reuse_artifact=True,
        )

    first = build()
    artifact.touch()  # Mocked saver; the second call must load the existing artifact.
    assert build() == first
    assert compiler.call_count == save.call_count == load.call_count == 1
    assert load.call_args.kwargs["expected_tokenizer_digest"] == "sha256:tokenizer"
    catalog.write_text('{"triples": []}')
    with pytest.raises(ValueError, match="catalog digest mismatch"):
        build()


def test_successful_child_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "out.json"
    process = Mock(pid=1234)
    process.__enter__ = Mock(return_value=process)
    process.__exit__ = Mock(return_value=False)

    def wait(**kwargs: Any) -> int:
        if kwargs:
            output.write_text('{"schema_version": "vllm-gr.offline.raw.v2"}')
        return 0

    process.wait.side_effect = wait
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(os, "killpg", Mock(), raising=False)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    monkeypatch.setenv("BUILDKITE_COMMIT", "tested-sha")
    raw = benchmark._run_scenario(
        output=output, model="model", triples=tmp_path / "triples", spec="1:128:128"
    )
    assert raw["source"]["git_sha"] == "tested-sha"
    assert json.loads(output.read_text()) == raw


def test_single_step_diagnostic_and_drain(monkeypatch: pytest.MonkeyPatch) -> None:
    class Client:
        def submit_once(self) -> None:
            pass

        def wait_final(self) -> None:
            pass

    class Runner:
        worker = SimpleNamespace(device=None)
        pending_plan = SimpleNamespace(execution=SimpleNamespace(kind="prefill"))

        def execute(self, *args: Any) -> None:
            pass

        def sample(self) -> None:
            pass

    class Event:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def record(self, stream: Any) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, other: Any) -> float:
            return 0.0

    for module, member, value in [
        ("vllm_gr.entrypoints.beam_search.client", "BeamSearchClient", Client),
        ("vllm_gr.v1.worker.npu.npu_beam_stage_runner", "NPUEagerBeamStageRunner", Runner),
    ]:
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**{member: value}))
    state: list[str] = []
    npu = SimpleNamespace(
        synchronize=lambda: state.append("drain"), current_stream=lambda: 0, Event=Event
    )
    monkeypatch.setattr(driver, "_get_npu", lambda: npu)

    def clock() -> int:
        state.append("clock")
        return len(state) * 1000

    monkeypatch.setattr(time, "perf_counter_ns", clock)

    def call(*args: Any) -> list[Any]:
        client, runner = Client(), Runner()
        client.submit_once()
        stage = SimpleNamespace(kind=SimpleNamespace(value="prefill"))
        runner.execute(SimpleNamespace(gr_stage_metadata={"request": stage}), None)
        runner.sample()
        client.wait_final()
        return [SimpleNamespace(sequences=[1])]

    monkeypatch.setattr(driver, "_run_beam_call", call)
    result = driver.measure_request_diagnostic(None, [{}], SimpleNamespace(max_tokens=3))
    assert state[:2] == ["drain", "clock"]
    assert (
        result["decode_ms"] == result["decode_gpu_compute_ms"] == result["prefill_cpu_lead_ms"] == 0
    )
