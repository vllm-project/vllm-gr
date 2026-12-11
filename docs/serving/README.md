# Online serving

<a id="api-server"></a>
<a id="choose-an-endpoint"></a>

Serve OneRec with [HTTP Beam completions](completions.md) via
`POST /v1/completions` or [experimental gRPC](grpc.md) for tokenized requests.

## Start and verify the server

To launch OneRec HTTP, follow the
[OneRec server example](../../examples/online_serving/beam_search/README.md#prepare-a-persistent-service)
for catalog and startup setup. Check readiness and retrieve the model name
after startup.

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models
```

## Deployment and monitoring

- [Inspect serving metrics](#read-prometheus-metrics).
- [Update model weights or the catalog](../user_guide/weight_update.md#serving-prerequisites)
  through a gRPC service with an HTTP management listener. The HTTP
  inference entrypoint does not enable these update endpoints.

### Read Prometheus metrics

After the HTTP server is ready, inspect its native vLLM metrics:

```bash
curl --fail http://127.0.0.1:8000/metrics
```

For end-to-end Beam latency and HTTP throughput, use the
[benchmark guide](../benchmarking/throughput.md). Historical phase counters
are covered under [benchmark compatibility](../benchmarking/throughput.md#benchmark-compatibility-with-older-servers).

### GR device metrics

GR metrics are enabled by default. `VLLM_GR_METRICS_ENABLED` accepts `1` to
enable them or `0` to disable them. The standalone exporter uses
`VLLM_GR_METRICS_PORT` and `VLLM_GR_METRICS_ADDR` (default address `127.0.0.1`).
Invalid metrics settings disable GR metrics in the affected process and log a
warning on first use; scheduling and inference continue. Restart the service
after correcting the settings.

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

Both backends use device events. A stage covers
preparation, forward/logits, candidate and Beam selection, and final device
packing when present. It excludes result D2H and host output materialization.
Stream idle gaps between enqueued operations are included; this is not a sum
of kernel active times.

NPU intermediate receipts can return before device execution completes, so
host receipt intervals cannot partition NPU Prefill and Decode. NPU retains
all SID events until the existing terminal packed D2H completes, then reports
their original SID labels. CUDA reads each SID's events after its existing
copy fence. The reading time differs; the phase boundaries and seconds units
are the same. No additional synchronization is required. CUDA also copies
small width counters with the existing output fence.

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

### Independent HTTP replicas

Start each CUDA replica on its own device and port with the same served model
name and compatible catalog configuration. Each process owns its own engine and
KV cache. Route requests through your HTTP proxy and send a
[`POST /v1/completions` request](completions.md#request) through it to verify
the deployment.
