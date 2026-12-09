# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Metric units, receipt isolation and shared-window behavior without a GPU."""

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from prometheus_client import CollectorRegistry

from vllm_gr.v1.metrics import gpu, prometheus, telemetry, throughput, timer

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture(autouse=True)  # type: ignore[misc]
def isolated_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    for name in (
        "ENABLED",
        "SAMPLE_EVERY",
        "PREFIX",
        "QUEUE_SIZE",
        "PORT",
        "ADDR",
    ):
        monkeypatch.delenv(f"VLLM_GR_METRICS_{name}", raising=False)
    monkeypatch.setenv("VLLM_GR_METRICS_SHARED_DIR", str(tmp_path))
    telemetry.metrics_config.cache_clear()
    yield
    telemetry.metrics_config.cache_clear()
    throughput._close_shared_windows()


def test_metrics_enabled_by_default_and_disabled_without_device_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert telemetry.metrics_config().enabled
    monkeypatch.setenv("VLLM_GR_METRICS_ENABLED", "0")
    telemetry.metrics_config.cache_clear()
    monkeypatch.setattr(torch, "Event", lambda **_: pytest.fail("disabled event allocation"))
    owner = SimpleNamespace(beam=SimpleNamespace(state=SimpleNamespace(device="cuda")))
    metrics = gpu.GPUStageMetrics(owner, 2)
    assert not metrics.enabled
    assert metrics.slots == []
    assert metrics.consume(0) is None


@pytest.mark.parametrize("failure", ["allocation", "record"])  # type: ignore[misc]
def test_cuda_event_failures_do_not_escape_timing_hooks(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            if failure == "allocation":
                raise RuntimeError("timing event allocation failed")

        def record(self) -> None:
            raise RuntimeError("timing event record failed")

    monkeypatch.setattr(torch, "Event", Event)
    original_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: original_empty(*a, dtype=kw["dtype"]))
    owner = SimpleNamespace(
        bindings=(0,), beam=SimpleNamespace(state=SimpleNamespace(device="cuda"))
    )
    metrics = gpu.GPUStageMetrics(owner, 1)
    metrics.begin(0, SimpleNamespace(owner_generation=1), owner)
    metrics.stop("stage_total")
    assert not metrics.enabled
    assert metrics.consume(0) is None


def test_prometheus_units_counting_and_duplicate_receipts() -> None:
    registry = CollectorRegistry()
    collector = prometheus.PrometheusMetricsCollector(registry)
    frame = {
        "version": 1,
        "generation": 7,
        "dispatch_id": 0,
        "sid_level": 1,
        "batch_size": 2,
        "stage_seconds": 0.012,
        "prefill_seconds": 0.012,
        "prompt_work": ((8, 3), (10, 6)),
        "prompt_samples_total_window_100ms": 7,
        "widths": (1, 4, 8),
        "device": {
            "sampled": True,
            "timings": {"forward": 0.004, "lineage_kv": 0.001},
            "effective_widths": [4, 3],
        },
    }
    key = ("processor", "batch", 7, 0)
    collector.observe("model", key, frame)
    collector.observe("model", key, frame)
    collector.observe(
        "model",
        ("processor", "batch", 7, "terminal"),
        {
            "version": 1,
            "terminal": True,
            "result_counts": [4, 3],
            "decode_seconds": 0.005,
            "prefill_decode_seconds": 0.017,
        },
    )

    def sample(name: str, labels: dict[str, str] | None = None) -> float | None:
        return cast(float | None, registry.get_sample_value(name, labels or {"model": "model"}))

    assert sample("vllm_gr_prompt_samples_total") == 2
    assert sample("vllm_gr_prompt_tokens_total") == 18
    assert sample("vllm_gr_cache_prefix_tokens_total", {"model": "model", "status": "hit"}) == 9
    assert sample("vllm_gr_cache_prefix_tokens_total", {"model": "model", "status": "miss"}) == 9
    assert sample("vllm_gr_batch_input_rows_sum") == 2
    assert sample("vllm_gr_batch_input_rows_count") == 1
    assert sample("vllm_gr_request_prefill_seconds_sum") == pytest.approx(0.012)
    assert sample("vllm_gr_request_prefill_decode_seconds_sum") == pytest.approx(0.017)
    assert sample("vllm_gr_prompt_samples_total_peak_100ms_maximum") == 7
    assert sample("vllm_gr_beam_result_count_sum") == 7
    assert collector.emission_errors == 0
    assert not any(
        "nll" in n or "token_code" in n for n in (*prometheus.HISTOGRAMS, *prometheus.COUNTERS)
    )


def test_peak_expires_without_new_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [10.0]
    monkeypatch.setattr(prometheus, "monotonic", lambda: now[0])
    registry = CollectorRegistry()
    collector = prometheus.PrometheusMetricsCollector(registry)
    collector._peak("model", 30)
    now[0] = 11.0
    collector._peak("model", 3)
    now[0] = 40.0
    collector.refresh_peaks()
    assert (
        registry.get_sample_value(
            "vllm_gr_prompt_samples_total_peak_100ms_maximum", {"model": "model"}
        )
        == 3
    )
    now[0] = 42.0
    collector.refresh_peaks()
    assert (
        registry.get_sample_value(
            "vllm_gr_prompt_samples_total_peak_100ms_maximum", {"model": "model"}
        )
        == 0
    )


def test_shared_window_combines_writers_and_expires(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [1_000_000_000]
    monkeypatch.setattr(throughput, "monotonic_ns", lambda: now[0])
    first = throughput.SharedPromptSampleWindow("model", "instance", tmp_path)
    second = throughput.SharedPromptSampleWindow("model", "instance", tmp_path)
    try:
        assert first.observe(2) == 2
        now[0] += 50_000_000
        assert second.observe(3) == 5
        now[0] += 50_000_000
        assert first.observe(1) == 4
        now[0] += 100_000_000
        assert second.observe(2) == 2
    finally:
        first.close()
        second.close()


def test_shared_window_overflow_reports_missing_aggregate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [1_000_000_000]
    monkeypatch.setattr(throughput, "monotonic_ns", lambda: now[0])
    window = throughput.SharedPromptSampleWindow("model", "instance", tmp_path, capacity=1)
    try:
        assert window.observe(2) == 2
        assert window.observe(3) is None
        now[0] += 100_000_000
        assert window.observe(1) == 1
    finally:
        window.close()


def test_shared_window_isolates_serving_instances(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(throughput, "monotonic_ns", lambda: 1_000_000_000)
    assert throughput.observe_total_prompt_samples(4, "model", "server-a") == 4
    assert throughput.observe_total_prompt_samples(4, "model", "server-b") == 4
    assert throughput.observe_total_prompt_samples(4, "model", "server-a") == 8


def test_shared_window_combines_spawned_enginecores() -> None:
    # Each child receives a serialized copy of the frontend's instance ID,
    # just as EngineCores do. Neither inherits this process's window cache.
    code = """
import json
import sys
from vllm_gr.v1.metrics import throughput
throughput.monotonic_ns = lambda: 1_000_000_000
config = json.loads(sys.argv[1])
print(throughput.observe_total_prompt_samples(4, "model", config["instance_id"]))
"""
    totals = []
    for instance_id in ("server-a", "server-a", "server-b"):
        result = subprocess.run(
            [sys.executable, "-c", code, json.dumps({"instance_id": instance_id})],
            check=True,
            capture_output=True,
            text=True,
        )
        totals.append(int(result.stdout))
    assert totals == [4, 8, 4]


def test_shared_window_missing_instance_disables_only_aggregate() -> None:
    assert throughput.observe_total_prompt_samples(4, "model", "") is None
    assert throughput.observe_total_prompt_samples(4, "model", "server-a") == 4


def test_terminal_metrics_never_read_token_ids_scores_or_parents() -> None:
    class CountsOnly:
        count = 4

        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"metric accessed sequence field {name}")

    session = SimpleNamespace(
        _metrics_started=True,
        owner_generation=1,
        batch_size=2,
        _metrics_prefill_seconds=0.010,
        _metrics_decode_seconds=0.005,
    )
    result = SimpleNamespace(
        failure=None,
        output=SimpleNamespace(
            items=(
                SimpleNamespace(item_index=0, sequences=CountsOnly()),
                SimpleNamespace(item_index=1, sequences=CountsOnly()),
            )
        ),
    )
    value = telemetry.terminal_metrics(session, result)
    assert value["result_counts"] == [4, 4]
    assert value["prefill_decode_seconds"] == pytest.approx(0.015)


def test_dispatch_receipt_intervals_allow_decode_lookahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView

    now = [1.0]
    monkeypatch.setattr(timer, "perf_counter", lambda: now[0])
    monkeypatch.setattr(
        BeamBatchExecutionView,
        "from_stage_metadata",
        lambda _: SimpleNamespace(input_width=1, output_width=4, candidate_top_k=8),
    )
    session = SimpleNamespace(
        _metrics_dispatch_timers={},
        _metrics_started=False,
        _metrics_prompt_work=(),
        _metrics_prompt_total_window_samples=None,
        _metrics_prompt_aggregation_error=False,
        _metrics_prefill_seconds=None,
        _metrics_decode_timer=None,
        _metrics_decode_seconds=None,
        request_ids=("a", "b"),
        owner_generation=1,
        batch_size=2,
        total_stages=2,
    )
    prefill = SimpleNamespace(dispatch_id=0, stage_index=0, num_prompt_tokens_by_request=(8, 10))
    decode = SimpleNamespace(dispatch_id=1, stage_index=1)
    scheduler = SimpleNamespace(vllm_config=SimpleNamespace(instance_id="server-a"))
    telemetry.stage_started(
        session,
        prefill,
        SimpleNamespace(num_scheduled_tokens={"a": 3, "b": 6}),
        scheduler=scheduler,
    )
    now[0] = 1.005
    telemetry.stage_started(session, decode, None, scheduler=scheduler)
    receipt = SimpleNamespace(produced_token_count=1, terminal_result=None, metrics=None)
    now[0] = 1.010
    first = telemetry.stage_finished(session, prefill, receipt, error=False)
    now[0] = 1.016
    second = telemetry.stage_finished(session, decode, receipt, error=False)
    assert first["prefill_seconds"] == pytest.approx(0.010)
    assert first["prompt_work"] == ((8, 3), (10, 6))
    assert first["prompt_samples_total_window_100ms"] == 2
    assert second["stage_seconds"] == pytest.approx(0.011)
    assert session._metrics_decode_seconds == pytest.approx(0.006)
    assert telemetry.stage_finished(session, decode, receipt, error=False) == {}


def test_device_events_use_completed_slot_and_seconds_without_synchronizing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]

    class FakeEvent:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing

        def record(self) -> None:
            self.stamp = now[0]

        def elapsed_time(self, end: "FakeEvent") -> float:
            return (end.stamp - self.stamp) * 1000

    monkeypatch.setattr(torch, "Event", FakeEvent)
    original_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: original_empty(*a, dtype=kw["dtype"]))
    owner = SimpleNamespace(
        bindings=(0, 1),
        beam=SimpleNamespace(
            state=SimpleNamespace(
                device="cuda", num_active_beams=torch.tensor([4, 3], dtype=torch.int32)
            )
        ),
    )
    metrics = gpu.GPUStageMetrics(owner, 2)
    metadata = SimpleNamespace(owner_generation=1)
    metrics.begin(0, metadata, owner)
    now[0] = 0.004
    metrics.stop("forward")
    with metrics.measure("beam_select"):
        now[0] += 0.001
    metrics.snapshot(owner, SimpleNamespace(output_width=4))
    metrics.stop("stage_total")
    metrics.enqueue_copy(0)
    metrics.begin(1, metadata, owner)
    now[0] += 0.020
    metrics.stop("forward")
    completed = metrics.consume(0)
    assert completed["timings"] == pytest.approx({"forward": 0.004, "beam_select": 0.001})
    assert completed["backend"] == "cuda"
    assert completed["stage_seconds"] == pytest.approx(0.005)
    assert completed["effective_widths"] == [4, 3]
    assert set(metrics.slots[0]) == {
        "events",
        "used",
        "running",
        "sampled",
        "candidate_width",
        "width",
        "device",
        "host",
    }


def test_reporter_flushes_received_samples_and_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    flushes: list[int] = []
    monkeypatch.setattr(prometheus, "_backend_flush", lambda: flushes.append(1))
    registry = CollectorRegistry()
    reporter = prometheus.MetricsReporter(
        lambda: prometheus.PrometheusMetricsCollector(registry), queue_size=2
    )
    try:
        assert reporter.observe(
            "model", ("batch", 1), {"version": 1, "terminal": True, "result_counts": [4]}
        )
        assert reporter.flush()
        assert registry.get_sample_value("vllm_gr_beam_result_count_sum", {"model": "model"}) == 4
        assert flushes
    finally:
        reporter.close()
