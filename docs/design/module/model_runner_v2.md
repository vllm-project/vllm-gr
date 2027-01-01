# ModelRunner V2 multi-batch execution

CUDA ModelRunner V2 executes a fixed-width Beam batch as one owner. Each prompt
retains a native request, and the worker produces one `GRWorkerResult` per
session (batch) carrying the per-item results. The scheduler counts logical
requests; the worker allocates the expanded Decode rows. See
[Beam batch execution](../feature/beam_batch_execution.md) for admission,
widths and generation limits; the [constraint-table example](../../configuration/constraint_tables.md#configure-the-engine)
covers engine setup. See
[ModelRunner selection](../../configuration/README.md#modelrunner-selection)
for the supported CUDA and Ascend runtimes.

## Reuse of native vLLM

Native `RequestState` and `BlockTables` own the request and KV data, including
Prefix Cache and block tables. For an eligible all-new Prefill batch, `CudaGRModelRunnerV2.add_requests` registers the batch itself through the same native
helpers and skips native sampler initialization. Other dispatches fall through
to native registration. At Decode, GR derives the expanded slot mapping from
native block IDs.

Eligibility is checked for every member before changing slots. Mixed or
unsupported batches retain native registration. Native input preparation can
reorder members; GR gathers the last-token logits in the original request order
before constrained selection.

## CUDA stage hooks contract

The [CUDA hooks](../../../vllm_gr/v1/worker/cuda/gpu_stage_hooks.py) bind V2
input storage, native output completion and graph replay. The shared stage
runner owns pending dispatches, cancellation and retirement. Each Decode
dispatch requires the scheduler to publish KV blocks for every request.
Native output bookkeeping completes after submission and before pending state
is cleared. An asynchronous consumer keeps its owner alive until it consumes
the output. Retirement removes all native request IDs in the batch.

### Decode storage

ModelRunner V2 uses views of fixed worker-owned Decode storage
(`V2InputBuffers`) across all batch sizes and dynamic Beam widths, and prepares
configured `(batch_size, width)` shapes at startup. When
`gr.decode_graph_widths` (`beam.graph_widths`) is set, V2 startup captures
every configured batch size across `beam_max_width` and the requested extra
widths (at most 8 distinct widths in total). Startup capture starts with the
largest admitted row count (`batch_size * width`) and works down across both
fixed and dynamic plans so native scratch grows before smaller graphs bind it,
avoiding stale pointers while preserving deployment order for failure
diagnostics. Changing the logical batch size, switching dynamic width
schedules, or alternating between fixed and dynamic Beam requests selects a
compatible graph or eager execution without discarding previously captured V2
graphs. Uncaptured dynamic widths capture lazily against the same shared
storage up to the 8-width cap; distinct widths beyond the cap run eager without
evicting captured graphs, and unused dynamic KV stage pools are pruned between
idle sessions. An unsupported capture can fall back per `(batch_size, width)`
shape after cleanup and a device-health check, and per-shape startup refusals
are surfaced in `gr_graph_status()` under `fallback_shapes`. Losing a graph
recorded as successfully captured at startup is an error and does not silently
recapture. Profiled prefix-length buckets have a separate
[capture policy](../feature/cuda_decode_attention.md#decode-graphs-and-fallback).

## Resource lifetime

[BeamDecodeGraph](../../../vllm_gr/v1/worker/cuda/beam_decode_graph.py) installs
its model wrapper only for warmup and capture. It restores the original model
on success or failure and rejects a change of model ownership. Replay calls
the captured graph directly after checking the model, context and input storage.
It selects a graph by batch size, beam width and the [Decode plan's static variant](../feature/cuda_decode_attention.md#decode-graphs-and-fallback).
The variant includes the segmented prefix bound and split parameters or the
fused launch configuration. Capture checks actual layer dispatch against the
plan before publication. Each runtime generation owns its
[Decode counters](../feature/cuda_decode_attention.md#inspect-actual-dispatch).

When CUDA Beam Decode has startup batches, V2 initializes prefix calibration
before native graph capture. Destroying a temporary calibration graph can
release a cuBLAS workspace on its capture stream. A Prefill graph captured
earlier on that stream could then replay with a stale address. Decode startup
reuses the worker's calibration result, including when calibration is disabled.

CUDA and ROCm leave KV cache selection to vLLM for multi-request FULL graphs.
Fixed KV can run a temporary graph memory profile before serving capture.
Extensible KV skips that pass, and Fixed KV can skip it too. Both paths use
the same calibration order regardless of profiling or a cached YAML file.

V2 Decode replay checks the captured model, context and input storage.
Reload and shutdown require dispatch and output-consumer drain
before they invalidate the Prefill and Decode bindings; a live borrower is
rejected. A subsequent capture uses fresh output storage.
`profile_cudagraph_memory` re-runs the GR capture plan and closes the V2
runtime in its `finally`, which deletes the runtime and the Decode graph.
An empty Prefill capture grid still profiles the memory required by any
configured Beam Decode graphs.

The V2 runner also has these limits:

- A legacy `beam_data` frame fails fast with a `ValueError` naming both
  remediations.
- Startup Decode capture covers only configured batch sizes that fit
  the effective Beam admission limit.
- Capture is disabled entirely when `beam_max_decode_steps <= 1`, because a
  one-token session completes in Prefill and never replays a Decode graph.
- A runtime capture refusal keeps only that `(batch_size, width, *variant)`
  eager for the rest of that generation. Other variants keep their graphs.

## Configuration and limits

Use the shared [Beam admission contract](../feature/beam_batch_execution.md#validation-boundaries)
and [CUDA Prefill capture requirements](../feature/cuda_prefill_graph.md#capture-shape-selection).
The entry points use this runner without a setting; see the
[ModelRunner selection](../../configuration/README.md#modelrunner-selection).

## Validation

| Test | Coverage |
| --- | --- |
| [Worker lifecycle tests](../../../tests/kernels/test_beam_stage_lifecycle_gpu.py) | Completion, cancellation and retirement. |
| [Multibatch graph tests](../../../tests/kernels/test_v2_multibatch_graphs_gpu.py) | Batch switching and replay. |
| [V2 patch tests](../../../tests/v1/worker/test_model_runner_v2_patch_gpu.py) | Input adaptation and native output completion. |
| [Stage binding tests](../../../tests/v1/worker/test_model_runner_stage_binding.py) | Concrete Runner stage dispatch and execute/sample ownership. |

## Source map

| File | Responsibility |
| --- | --- |
| [Stage hooks](../../../vllm_gr/v1/worker/cuda/gpu_stage_hooks.py) | Bind V2 input, output and graph operations. |
| [CUDA stage runner](../../../vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py) | Owns pending dispatches, status copies and retirement. |
| [V2 resources](../../../vllm_gr/v1/worker/cuda/v2/gpu_model_runner_v2_resources.py) | Owns the V2 runtime, Decode graphs and cleanup checks. |
| [V2 ModelRunner](../../../vllm_gr/v1/worker/cuda/v2/model_runner.py) | Owns the concrete GR Runner subclass and its native lifecycle integration. |
| [V2 runner adaptation helpers](../../../vllm_gr/v1/worker/cuda/v2/gpu_model_runner_v2_patch.py) | Adapt native input preparation and output completion. |
| [GR startup](../../../vllm_gr/v1/worker/gr_startup.py) | Decides which capture sizes and widths are installed at startup. |
