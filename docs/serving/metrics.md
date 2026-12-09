# Serving metrics

Use the HTTP server's native vLLM `/metrics` endpoint to monitor request
activity.

## Read Prometheus metrics

Use this command against a local instance.

```bash
curl --fail http://127.0.0.1:8000/metrics
```

## Measure Beam latency

GR metrics are enabled by default. Set `VLLM_GR_METRICS_ENABLED=0` to disable
them. The standalone exporter uses `VLLM_GR_METRICS_PORT` and
`VLLM_GR_METRICS_ADDR` (default address `127.0.0.1`).

The default Prometheus prefix is `vllm_gr`. Times are in seconds, SID levels
are one-based, and each timing observation represents one batch execution.
The existing metric names are used on both CUDA and NPU:

| Metric | CUDA and NPU boundary |
| --- | --- |
| `vllm_gr_request_prefill_seconds` | SID 1 device stream interval. |
| `vllm_gr_request_decode_seconds` | Sum of SID 2 and later device stream intervals. |
| `vllm_gr_request_prefill_decode_seconds` | Sum of all device SID intervals from a complete successful batch. |
| `vllm_gr_stage_elapsed_seconds` | Device stream interval, by `sid_level`. |
| `vllm_gr_stage_forward_seconds` | Device preparation and forward/logits. |
| `vllm_gr_gr_processing_seconds` | Component interval with `component` and `clock` labels. |

The phase and stage latency metric names are unchanged. Both backends now use
device Events rather than dispatch/receipt wall timers. A stage covers
preparation, forward/logits, candidate and Beam selection, and final device
packing when present. It excludes result D2H and host output materialization.
Stream idle gaps between enqueued operations are included; this is not a sum
of kernel active times.

NPU intermediate receipts can return before device execution completes, so
host receipt intervals cannot partition NPU Prefill and Decode. NPU retains
all SID events until the existing terminal packed D2H completes, then reports
their original SID labels. CUDA reads each SID's events after its existing
copy fence. The reading time differs; the phase boundaries and seconds units
are the same. No extra synchronization or device copy is added.

`VLLM_GR_METRICS_SAMPLE_EVERY=N` samples device timings every Nth session
generation. Phase and stage latency histograms use completed device samples;
input and result counts are not device-sampled. Prefill is reported when its
valid SID interval arrives; Decode and the paired total require all SID
intervals from that batch. Missing device intervals do not fall back to host
receipt times. Device timing errors do not replace inference results or skip
release; native device/D2H failures still propagate.

Do not add component intervals to a full stage interval: they overlap.

Both paths report `constraint_select`, `beam_select`, and `final_pack` device
components when executed. `constraint_select` includes full-vocabulary TopK
in unconstrained mode. CUDA also reports `lineage_kv`; NPU has no independent
lineage/KV interval. Components need not partition the full stage.

To measure end-to-end latency, use the [Beam performance workload](../cli/bench/beam_performance.md)
or the [online throughput benchmark](../benchmarking/throughput.md). Hold the
model, prompt length, width, cache mode and warmup constant. Offline CUDA
timing includes candidate text materialization. Online timing also includes
transport and serving overhead.

## Benchmark compatibility with older servers

The OneRec online benchmark can report historical Prefill, Decode and sort
times when the server supplies those counters and the request count. Both
snapshots must have complete, matching label sets and nondecreasing counters.
A missing or reset series makes the phase summary unavailable. An optional
total-beams counter, when present, must pass the same checks.

!!! note "Benchmark isolation"

    These counters cover all server traffic. Isolate the workload before
    attributing server-wide deltas to one benchmark run.
