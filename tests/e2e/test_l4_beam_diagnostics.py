# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host checks for the post-gate L4 diagnostic."""

import json
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from benchmarks.beam_search import measure_latency as driver
from tests.e2e import diagnose_l4_beam as probe

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("status", [0, 1, 2, -15])  # type: ignore[misc]
def test_probe_never_replaces_gate_verdict(tmp_path: Path, status: int) -> None:
    (tmp_path / "setup.json").write_text("{}")
    with (
        patch.object(probe, "monitor", return_value=nullcontext()),
        patch.object(
            subprocess,
            "run",
            side_effect=[
                SimpleNamespace(returncode=status),
                subprocess.TimeoutExpired("trace", 900),
            ],
        ) as run,
    ):
        assert probe.run_gate(["pytest"], tmp_path) == (143 if status == -15 else status)
    assert run.call_count == (2 if status in (0, 1) else 1)
    if run.call_count == 2:
        assert run.call_args.args[0][-1] == "--trace"


def test_gpu_sampler_stops_on_gate_error(tmp_path: Path) -> None:
    with (
        patch.object(
            subprocess, "run", return_value=SimpleNamespace(stdout="clocks_event_reasons.active")
        ),
        patch.object(subprocess, "Popen") as launch,
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        launch.return_value.poll.return_value = None
        with probe.monitor(tmp_path):
            raise RuntimeError("interrupted")
    assert "clocks_event_reasons.active" in launch.call_args.args[0][1]
    launch.return_value.terminate.assert_called_once()
    launch.return_value.wait.assert_called_once()


def test_continuous_batches_use_one_engine_and_exclude_warmup(tmp_path: Path) -> None:
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("example")
    setup = dict(
        model="model",
        revision="rev",
        prompt=str(prompt),
        beam_width=128,
        generated_steps=3,
        input_tokens_including_sid_begin=1024,
        warmup_runs=10,
        measured_runs=20,
        artifact_digest="table",
        tokenizer_digest="tokenizer",
        benchmark_driver_sha256="driver",
    )
    driver.write_json(tmp_path / "setup.json", setup)
    original = tmp_path / "prompt_token_ids.json"
    original.write_bytes(b"{}")
    llm = Mock()
    llm.collective_rpc.return_value = []
    scheduler = llm.llm_engine.engine_core.engine_core.scheduler
    scheduler.kv_cache_manager.block_pool.get_num_free_blocks.return_value = 50
    helper = SimpleNamespace(verify_model_runner=Mock(return_value=["v2"]))

    def offline(args: Any, text: str, result: dict[str, Any]) -> None:
        assert text == "example"
        (args.output_dir / "prompt_token_ids.json").write_bytes(original.read_bytes())
        for b in args.batch_sizes:
            for _ in range(30):
                driver._measure_offline_batch(llm, [], None, None, [[1]] * 4, b, 128)
            result["cases"].append(b)
        result["vllm_version"] = "test"

    with (
        patch.dict(sys.modules, {"tests.e2e.run_offline_benchmark_gpu": helper}),
        patch.object(time, "sleep") as pause,
        patch.object(driver, "run_offline", offline),
        patch.object(driver, "_measure_offline_batch", return_value=999.0) as warmup,
        patch.object(
            probe,
            "trace_batch",
            return_value={"total_ms": 9.0, "prefill_ms": 6.0, "decode_ms": 2.0},
        ) as trace,
    ):
        probe.trace(tmp_path)
    helper.verify_model_runner.assert_called_once_with(llm, "v2")
    pause.assert_called_once_with(60)
    assert warmup.call_count == 110
    assert trace.call_count == 220
    assert all(c.args[0] is llm for c in trace.call_args_list)
    data = json.loads((tmp_path / "diagnostics/stages.json").read_text())
    assert data["complete"]
    rounds = data["rounds"]
    assert [r["batch"] for r in rounds] == [1, 2, 4] + [4] * 5 + [4, 2, 1]
    assert [r["label"] for r in rounds[3:8]] == [f"continuous-{i}" for i in range(1, 6)]
    assert all(len(r["samples"]) == 20 and r["means"]["total_ms"] == 9.0 for r in rounds)
    assert all(r["before"]["free_kv_blocks"] == r["after"]["free_kv_blocks"] == 50 for r in rounds)
    assert not (tmp_path / "offline.json").exists()


def test_nested_device_spans_are_not_added_to_host_total() -> None:
    accelerator = Mock()
    accelerator.memory_allocated.return_value = 10
    accelerator.memory_reserved.return_value = 20
    sid = ["<|sid_begin|>", "<s_a_1>", "<s_b_2>", "<s_c_3>", "<|sid_end|>"]
    tokenizer = Mock()
    tokenizer.convert_ids_to_tokens.return_value = sid
    tokenizer.decode.return_value = "".join(sid)
    llm = Mock()
    llm.beam_search.return_value = [
        SimpleNamespace(
            prompt_token_ids=[42],
            sequences=[SimpleNamespace(token_ids=range(5), cumulative_logprob=-1)],
        )
    ]

    def diagnose(model: Any, ids: Any, params: Any, api: str, call: Any) -> dict[str, float]:
        assert api == "v1" and model is llm
        call([{"prompt_token_ids": ids[0]}], params)
        return dict(
            prefill_ms=5,
            decode_ms=2,
            prefill_gpu_compute_ms=4,
            decode_gpu_compute_ms=1,
            prefill_dispatch_ms=1,
            prefill_device_idle_ms=1,
            decode_device_idle_ms=1,
        )

    modules = {
        "torch": SimpleNamespace(accelerator=accelerator),
        "tests.e2e.run_offline_benchmark_gpu": SimpleNamespace(measure_request_diagnostic=diagnose),
    }
    with (
        patch.dict(sys.modules, modules),
        patch.object(time, "perf_counter_ns", side_effect=[i * 1000000 for i in (0, 8, 9, 12, 13)]),
        patch.object(
            probe, "counters", side_effect=[{"caller_runqueue_ms": 1}, {"caller_runqueue_ms": 3}]
        ),
    ):
        row = probe.trace_batch(llm, [[42]], None, tokenizer, 1)
    assert row["total_ms"] == 13
    assert [row[k] for k in ("search_host_ms", "materialize_ms", "detokenize_ms", "sync_ms")] == [
        8,
        1,
        3,
        1,
    ]
    assert row["prefill_ms"] == 5 and row["decode_ms"] == 2
    assert row["caller_runqueue_ms"] == 2
    accelerator.synchronize.assert_called_once()
