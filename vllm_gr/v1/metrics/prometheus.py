# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Prometheus observations on a bounded frontend queue, independent of device clocks."""

from __future__ import annotations

import atexit
import logging
import math
import os
from collections import OrderedDict, deque
from collections.abc import Callable
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any

import regex as re

from vllm_gr.v1.metrics.hooks import TELEMETRY_KEY, TELEMETRY_MODEL_KEY
from vllm_gr.v1.metrics.telemetry import metrics_config

logger = logging.getLogger(__name__)
_TIME_BUCKETS = (
    0,
    0.00001,
    0.000025,
    0.00005,
    0.0001,
    0.00025,
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1,
    2.5,
    5,
    10,
    30,
    60,
)
_COUNT_BUCKETS = (
    0,
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
)
HISTOGRAMS: dict[str, tuple[str, tuple[str, ...], tuple[float, ...]]] = {
    "request.prefill.seconds": (
        "First SID device stream interval, excluding result D2H.",
        ("model",),
        _TIME_BUCKETS,
    ),
    "request.decode.seconds": (
        "Sum of Decode SID device stream intervals, excluding result D2H.",
        ("model",),
        _TIME_BUCKETS,
    ),
    "request.prefill_decode.seconds": (
        "Paired prefill and decode stage intervals.",
        ("model",),
        _TIME_BUCKETS,
    ),
    "stage.elapsed.seconds": (
        "Device stream interval per SID batch, excluding result D2H.",
        ("model", "sid_level"),
        _TIME_BUCKETS,
    ),
    "stage.forward.seconds": (
        "Device preparation and forward/logits interval.",
        ("model", "sid_level"),
        _TIME_BUCKETS,
    ),
    "gr.processing.seconds": (
        "GR component interval.",
        ("model", "sid_level", "component", "clock"),
        _TIME_BUCKETS,
    ),
    "prompt.length": ("Input prompt length including cache reuse.", ("model",), _COUNT_BUCKETS),
    "batch.input_rows": ("Actual input rows per first-stage batch.", ("model",), _COUNT_BUCKETS),
    "prompt.samples.total_peak_100ms": (
        "Instance/model rows dispatched in the preceding 100 ms.",
        ("model",),
        _COUNT_BUCKETS,
    ),
    "beam.width": (
        "Configured or effective beam width per input.",
        ("model", "sid_level", "kind"),
        _COUNT_BUCKETS,
    ),
    "beam.result_count": ("Final candidates returned per input.", ("model",), _COUNT_BUCKETS),
}
COUNTERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "prompt.samples": ("Input rows entering the first GR stage.", ("model",)),
    "prompt.tokens": ("Input prompt tokens including cache reuse.", ("model",)),
    "cache.prefix.tokens": ("Reused or locally computed prompt tokens.", ("model", "status")),
    "prompt.tokens_by_source": (
        "Prompt work partitioned by execution source.",
        ("model", "source"),
    ),
    "batch.executions": ("First-stage batches by actual row count.", ("model", "batch_size")),
    "stage.device_samples": ("Received sampled device batches.", ("model", "sid_level")),
    "beam.invalid.result_count": ("Malformed final result member metadata.", ("model", "reason")),
    "batch.failures": ("Failed batches, separate from candidate counts.", ("model", "reason")),
    "metrics.dropped": ("Telemetry frames dropped by the frontend queue.", ("reason",)),
    "metrics.aggregation.errors": ("Unreported shared 100 ms samples.", ("model",)),
}
# A native Histogram retains buckets, sum and count, not an exact maximum.
# This auxiliary Gauge exposes an exact recent maximum for public scrapers.
GAUGES: dict[str, tuple[str, tuple[str, ...]]] = {
    "prompt.samples.total_peak_100ms.maximum": (
        "Maximum reported instance/model 100 ms row count over the preceding 30 seconds.",
        ("model",),
    ),
}
_backend_flush: Callable[[], None] | None = None


def metric_name(prefix: str, name: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_:]", "_", f"{prefix}.{name}")
    return value if re.match(r"[a-zA-Z_:]", value) else "_" + value


def set_backend_flush(callback: Callable[[], None]) -> None:
    """Optional flush hook for an external metrics transport adapter."""
    global _backend_flush
    _backend_flush = callback


class PrometheusMetricsCollector:
    def __init__(self, registry=None):
        import prometheus_client as client

        self.registry = registry if registry is not None else client.REGISTRY
        self._seen = OrderedDict()
        self._peaks = {}
        self.emission_errors = 0
        prefix = metrics_config().prefix
        self.histograms = {
            n: client.Histogram(
                metric_name(prefix, n), help_text, labels, buckets=buckets, registry=self.registry
            )
            for n, (help_text, labels, buckets) in HISTOGRAMS.items()
        }
        self.counters = {
            n: client.Counter(metric_name(prefix, n), help_text, labels, registry=self.registry)
            for n, (help_text, labels) in COUNTERS.items()
        }
        self.gauges = {
            n: client.Gauge(
                metric_name(prefix, n),
                help_text,
                labels,
                registry=self.registry,
                multiprocess_mode="livemax",
            )
            for n, (help_text, labels) in GAUGES.items()
        }

    def _emit(self, kind, name, value, tags):
        if not math.isfinite(value):
            return
        try:
            label_names = HISTOGRAMS[name][1] if kind == "histogram" else COUNTERS[name][1]
            label_values = tuple(tags[label] for label in label_names)
            if kind == "histogram":
                self.histograms[name].labels(*label_values).observe(value)
            else:
                self.counters[name].labels(*label_values).inc(value)
        except Exception:
            self.emission_errors += 1
            if self.emission_errors == 1:
                logger.exception("GR metric observation failed; inference continues")

    def _timer(self, name, value, tags):
        self._emit("histogram", name, value, tags)

    def _counter(self, name, value, tags):
        self._emit("counter", name, value, tags)

    def _peak(self, model, value):
        now = monotonic()
        queue = self._peaks.setdefault(model, deque())
        while queue and queue[-1][1] <= value:
            queue.pop()
        queue.append((now, value))
        self.refresh_peaks()

    def refresh_peaks(self):
        now = monotonic()
        for model, queue in self._peaks.items():
            while queue and queue[0][0] <= now - 30:
                queue.popleft()
            self.gauges["prompt.samples.total_peak_100ms.maximum"].labels(model).set(
                queue[0][1] if queue else 0
            )

    def observe(self, model, key, value):
        if value.get("version") != 1 or key in self._seen:
            return
        self._seen[key] = None
        if len(self._seen) > 4096:
            self._seen.popitem(last=False)
        tags = {"model": model}
        if value.get("terminal"):
            for n in value.get("result_counts", ()):
                self._timer("beam.result_count", n, tags)
            for reason, n in value.get("invalid_counts", {}).items():
                self._counter("beam.invalid.result_count", n, {**tags, "reason": reason})
            failure = value.get("failure")
            if failure:
                known = {
                    "no_valid_beams",
                    "beam_device_error",
                    "worker_output_error",
                    "beam_final_output_error",
                    "worker_protocol_error",
                    "native_termination_without_gr_result",
                }
                self._counter(
                    "batch.failures",
                    1,
                    {**tags, "reason": failure if failure in known else "other"},
                )
            if "decode_seconds" in value:
                self._timer("request.decode.seconds", value["decode_seconds"], tags)
            if "prefill_decode_seconds" in value:
                self._timer("request.prefill_decode.seconds", value["prefill_decode_seconds"], tags)
            return
        stage_tags = {**tags, "sid_level": str(value["sid_level"])}
        if "stage_seconds" in value:
            self._timer("stage.elapsed.seconds", value["stage_seconds"], stage_tags)
        if "prefill_seconds" in value:
            self._timer("request.prefill.seconds", value["prefill_seconds"], tags)
        prompts = value.get("prompt_work", ())
        if prompts:
            self._counter("prompt.samples", len(prompts), tags)
            self._timer("batch.input_rows", len(prompts), tags)
            self._counter("batch.executions", 1, {**tags, "batch_size": str(len(prompts))})
            peak = value.get("prompt_samples_total_window_100ms")
            if type(peak) is int and peak >= len(prompts):
                self._timer("prompt.samples.total_peak_100ms", peak, tags)
                self._peak(model, peak)
            if value.get("prompt_samples_aggregation_error"):
                self._counter("metrics.aggregation.errors", 1, tags)
        for prompt, work in prompts:
            self._counter("prompt.tokens", prompt, tags)
            self._timer("prompt.length", prompt, tags)
            hit = prompt - work
            for status, n in [("hit", hit), ("miss", work)]:
                self._counter("cache.prefix.tokens", n, {**tags, "status": status})
            for source, n in [("local_compute", work), ("local_cache_hit", hit)]:
                self._counter("prompt.tokens_by_source", n, {**tags, "source": source})
        for kind, n in zip(("input", "target", "candidate_per_parent"), value.get("widths", ())):
            for _ in range(value["batch_size"]):
                self._timer("beam.width", n, {**stage_tags, "kind": kind})
        device = value.get("device")
        if not device or not device.get("sampled", False):
            return
        for stage in device.get("stages", (device,)):
            device_tags = {
                **stage_tags,
                "sid_level": str(stage.get("sid_level", value["sid_level"])),
            }
            self._observe_device(
                stage, device_tags, device_clock=device.get("backend") in ("cuda", "npu")
            )

    def _observe_device(self, device: dict, stage_tags: dict, *, device_clock: bool) -> None:
        if not device.get("sampled", False):
            return
        self._counter("stage.device_samples", 1, stage_tags)
        if device_clock and "stage_seconds" in device:
            self._timer("stage.elapsed.seconds", device["stage_seconds"], stage_tags)
        for component, seconds in device.get("timings", {}).items():
            if component == "forward":
                self._timer("stage.forward.seconds", seconds, stage_tags)
            else:
                clock = "host" if component == "output_materialize" else "device"
                self._timer(
                    "gr.processing.seconds",
                    seconds,
                    {**stage_tags, "component": component, "clock": clock},
                )
        for n in device.get("effective_widths", ()):
            self._timer("beam.width", n, {**stage_tags, "kind": "effective"})

    def flush(self):
        self.refresh_peaks()
        if _backend_flush is not None:
            _backend_flush()


class MetricsReporter:
    def __init__(self, collector_factory=PrometheusMetricsCollector, queue_size=None):
        self.pid = os.getpid()
        self._queue: Queue[Any] = Queue(maxsize=queue_size or metrics_config().queue_size)
        self._closed = False
        self.dropped = 0
        self.report_errors = 0
        self.collector = None
        self._thread = Thread(
            target=self._run, args=(collector_factory,), daemon=True, name="gr-metrics"
        )
        self._thread.start()
        atexit.register(self.close)

    def observe(self, model, key, value):
        if self._closed:
            return False
        try:
            self._queue.put_nowait((model, key, value))
            return True
        except Full:
            self.dropped += 1
            return False

    def _run(self, factory):
        try:
            self.collector = factory()
            config = metrics_config()
            if config.prometheus_port is not None:
                import prometheus_client

                prometheus_client.start_http_server(
                    config.prometheus_port,
                    addr=config.prometheus_addr,
                    registry=self.collector.registry,
                )
        except Exception:
            self.report_errors += 1
            logger.exception("GR metrics initialization failed; inference continues")
        reported = 0
        tick = monotonic()
        while True:
            try:
                item = self._queue.get(timeout=1)
            except Empty:
                if self.collector is not None:
                    try:
                        self.collector.flush()
                    except Exception as error:
                        self.report_errors += 1
                        logger.debug("GR metrics flush failed: %s", error, exc_info=True)
                continue
            try:
                if item is None:
                    return
                if isinstance(item, Event):
                    try:
                        if self.collector is not None:
                            self.collector.flush()
                    finally:
                        item.set()
                elif self.collector is not None:
                    if self.dropped > reported:
                        self.collector._counter(
                            "metrics.dropped", self.dropped - reported, {"reason": "queue_full"}
                        )
                        reported = self.dropped
                    self.collector.observe(*item)
                    if monotonic() - tick >= 1:
                        self.collector.refresh_peaks()
                        tick = monotonic()
            except Exception:
                self.report_errors += 1
                logger.exception("GR metrics report failed; inference continues")
            finally:
                self._queue.task_done()

    def flush(self, timeout=5.0):
        if self._closed:
            return False
        deadline = monotonic() + max(0, timeout)
        barrier = Event()
        try:
            self._queue.put(barrier, timeout=max(0, deadline - monotonic()))
        except Full:
            return False
        return (
            barrier.wait(max(0, deadline - monotonic()))
            and self.report_errors == 0
            and self.dropped == 0
            and self.collector is not None
            and self.collector.emission_errors == 0
        )

    def close(self, timeout=2.0):
        if self._closed or self.pid != os.getpid():
            return
        self.flush(timeout)
        self._closed = True
        try:
            self._queue.put(None, timeout=timeout)
        except Full:
            return
        self._thread.join(timeout)


_reporter = None
_reporter_lock = Lock()


def get_metrics():
    global _reporter
    with _reporter_lock:
        if _reporter is None or _reporter.pid != os.getpid():
            _reporter = MetricsReporter()
    return _reporter


def consume_outputs(processor, outputs):
    try:
        enabled = metrics_config().enabled
    except Exception:
        enabled = False
        logger.exception("GR metrics configuration unavailable; inference continues")
    for output in outputs:
        # Only telemetry is consumed here. Native tokens, batch results and
        # their processing remain outside this exception boundary.
        try:
            params = getattr(output, "kv_transfer_params", None) or {}
            values = params.pop(TELEMETRY_KEY, ())
            if not values:
                continue
            model = params.pop(TELEMETRY_MODEL_KEY, "gr")
            if not enabled:
                continue
            try:
                reporter = get_metrics()
            except Exception:
                # Avoid retrying failed initialization for every output in
                # this native batch; every output still reaches its consumer.
                enabled = False
                logger.exception("GR metrics reporter unavailable; inference continues")
                continue
            for value in values:
                try:
                    key = (
                        id(processor),
                        output.request_id,
                        value["generation"],
                        "terminal" if value.get("terminal") else value["dispatch_id"],
                    )
                    reporter.observe(model, key, value)
                except Exception:
                    logger.exception("GR metrics frame unavailable; inference continues")
        except Exception:
            logger.exception("GR metrics output unavailable; inference continues")


def flush_metrics(timeout=5.0):
    return _reporter.flush(timeout) if _reporter is not None else True
