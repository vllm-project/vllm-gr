# CUDA Beam Decode attention

Each beam attends to the paged prompt KV shared by all beams of that prompt
and the suffix KV for its own selected tokens. The default path computes
prefix attention first and combines it with the suffix. Full fusion reads
both histories in one launch.

## One plan per Decode stage

The V2 metadata builder (`build_async`) chooses an immutable `BeamDecodePlan`
from host lengths, the worker's calibration, the resolved Decode FA version
and the KV layout. The graph lookup and all attention layers share this plan.

```mermaid
flowchart TD
    H["Host lengths, model geometry, device and policy"] --> S{"Calibrated FA2 split fits and wins?"}
    S -->|Yes| P["Segmented prefix"]
    S -->|No| F{"Full fusion enabled and supported?"}
    F -->|Yes| K["Fused prefix and suffix"]
    F -->|No| N["Native prefix"]
    P --> D["BeamDecodePlan"]
    K --> D
    N --> D
    D --> G{"Verified graph for this variant?"}
    G -->|Hit| R["Replay with updated device buffers"]
    G -->|New variant| C["Capture and check every layer"]
    C -->|Match| R
    C -->|Refused, fallback allowed| E["Eager forward with layer checks"]
    G -->|Graphs disabled or refused| E
    E --> T["Worker Decode counters"]
    R --> T
```

With `prefix_policy: auto`, a calibrated FA2 split takes priority even when
`enable_fused_beam_decode` is true. If there is no usable split, full fusion
requires explicit opt-in and an eligible launch. Otherwise the plan is
`native`. Batch-invariant mode disables both optimizations. Generic attention
without a stage plan keeps its per-call selection.

The diagram below shows the two-stage path for `native` and `segmented`.
Both can still use the short-suffix optimization. A `fused` plan bypasses
both stages.

![Block diagram: shared prompt pages feed native or segmented prefix attention, which produces prefix output and FP32 LSE; both suffix paths combine the prefix state with per-beam suffix KV to produce per-beam output.](../../assets/cuda_decode_attention.svg)

| Color or shape | Meaning |
| --- | --- |
| Green | Shared input: prompt pages or per-beam suffix KV. |
| Orange | Attention work. |
| Pink | Partial state carried between stages. |
| Cyan | Final per-beam output. |
| Yellow diamond | Independent suffix-path choice. |

## How it works

### Shared prompt prefix

Native FlashAttention reads the prompt pages. Prefix segmentation is opt-in:
it runs only with `prefix_policy: auto` (the default is `off`). For eligible
FA2 shapes, the prefix planner divides the pages into segments when device
calibration predicts a gain. A plan is accepted only when all of these hold:

- Calibration data is present, and the predicted plan needs at least two
  segments.
- The split saves at least 5% over the unsplit chain
  (`native / predicted >= 1.05`) and leaves at least 1.5x headroom.
- The unsplit chain takes at least `prefix_min_chain_us`.
- The segment count evenly divides the page count of the chosen bucket.
- Attention metadata allows splitting (`max_num_splits == 0`) and the block
  table fits the rounded-up page range for every segment.

The planner builds a virtual batch of page ranges for one FA call and merges
the partial results in FP32. Empty segments are masked and the final segment
can be shorter. Both prefix paths produce attention output in the activation
dtype and its natural-log normalizer (LSE) in FP32.

### Per-beam suffix and final merge

The fused path applies to pure incremental Decode with one query per beam and a
live, eligible pool. It reads the beam's suffix KV, computes attention and
combines it with the prefix state in one launch. Eligible shapes use a fused
Gluon kernel; other shapes use the generic Triton kernel. The packed path
copies suffix KV into a packed layout, runs suffix attention and merges the
partial outputs. Both paths handle an empty prefix.

A valid mixed standard/Beam batch uses the packed path. A missing session or
multiple queries per incremental beam is an input error, detected before
attention or cache writes.

Fusion can be enabled only when the attention backend and model support it:
a configured maximum width, a positive pool capacity, an integral
query-to-KV head ratio, at least one KV head, a head size in `(0, 256]` that is
a multiple of 8, an available FA2/FA3/FA4 backend, a CUDA device, and a model
dtype of FP16, BF16 or FP32. The attention must be unwindowed and without
ALiBi, softcap or sinks. Invalid static configurations fail at initialization.

### Decode graphs and fallback

The graph registry appends the plan's static variant to batch size and beam
width. The runtime uses the same key for capture failures.

| Plan | Extra graph key fields |
| --- | --- |
| `native` | None |
| `segmented` | Length bucket, FA version, split count and segment count |
| `fused` | Zero bucket, FA version, tile M and N, warps and pipeline stages |

Segmented lengths round up to a page through 1024 tokens and then to the
1024-token ladder, capped at page-aligned model capacity. Startup replaces a
segmented plan with a native plan at model capacity. For SM80 FA2, startup
also uses model capacity to choose which backend to warm up because its
dummy prefix contains one token. If a later stage needs native attention, it can
capture the native variant alongside the live fused startup graph. Losing
a published graph is still an error. New variants can cost capture time and
graph memory on first use. Replay reads changing lengths, page IDs, Decode
step and active masks from stable device buffers.

Each layer checks its actual tensors and attention features before launching
the selected backend. A failed eligibility check uses the native path.
Capture verifies the variant and requires one matching observation per
layer before publishing a graph. A missing observation, mixed backends or
a layer fallback rejects the capture. The existing recovery path checks
device health before permitting eager execution. Unexpected errors propagate.

### Strict fusion

Use this startup YAML to require fused FA3 on a supported SM90 model.
The native attention setting selects the Decode FA version. The GR Prefill
override does not select the Decode version.

```yaml
attention-config:
  backend: CUSTOM
  flash_attn_version: 3
gr:
  enable_fused_beam_decode: true
  beam_decode_strict: true
  prefix_policy: "off"
```

The same boolean is available in the Python `gr` mapping and as
`--gr.beam_decode_strict true` on `vllm serve --gr`. It defaults to
`false`. Setting it without enabling fusion is a configuration error.
Omit the FA version to require fusion with the automatically resolved version.

Strict mode rejects a non-fused plan, an FA mismatch, a mixed batch or a
layer that cannot use its fused launch. For example, an unaligned FA3
cache raises an error with `fa3_alignment`. A winning calibrated FA2 split
with `prefix_policy: auto` raises `segmented`. Set the policy to `off` for
an isolated fusion test. Rejections can surface during startup capture or
the first affected request. No rejected stage counts as a successful Decode.

Strict mode applies to the attention backend. A recoverable graph refusal
can still run fused attention eagerly. Check the replay counters separately
when testing CUDA Graphs. Standard Prefill and ordinary attention are unchanged.

### Inspect actual dispatch

Take two snapshots through `llm.llm_engine.collective_rpc("get_gr_beam_graph_runtime_stats")`
and subtract each worker's `beam_decode` counters over the measured window.
They reset with the V2 runtime generation. Missing entries count as zero.

| Counter | Meaning |
| --- | --- |
| `planned` | Requested backend per completed Decode stage |
| `actual` | Observed backend, `mixed` for different layers or `unknown` for incomplete evidence |
| `eager`, `replay` | Actual backend by execution mode. Replay uses the validated capture. |
| `fallbacks` | First attention fallback reason per stage, such as `fa3_alignment` |
| `graph_fallbacks` | Stages served eagerly after `startup_capture` or `runtime_capture` refusal |

Prefill, graph warmups, the capture itself and failed forwards do not
increment these counters. A count represents a successful host dispatch.
It does not imply GPU completion, a kernel count or a speedup.

## Configuration

| GR setting | Effect |
| --- | --- |
| `prefix_policy` | `off` (default) disables segmentation. `auto` allows calibrated segmentation of eligible paged FA2 shapes. |
| `prefix_calibration` | `false` disables segmentation outright, not only measurement. |
| `prefix_calibration_path`, `prefix_min_chain_us` | Select the calibration profile and the minimum predicted unsplit chain time for segmentation. |
| `enable_short_suffix_attention` | Defaults to `true` on eligible CUDA CUSTOM engines. Set to `false` under `gr` at startup to use the packed path. |
| `enable_fused_beam_decode` | Defaults to `false`. Allows a single launch for eligible pure CUDA Beam Decode when no calibrated split is selected. |
| `beam_decode_strict` | Defaults to `false`. Requires fusion to be enabled and forbids Beam Decode attention fallback. |

The fused kernel scans paged prefix KV and each beam's private suffix KV in one
program. Both regions contribute to one attention distribution. The host selects
a fixed launch configuration before dispatch. For short,
uniform SM80 prefixes with two private tokens, it estimates the CTA count
from the general tile, the number of KV heads and the GQA group size. It
compares that count with the device's SM count to select a tile. Ragged
and dynamic FA2 requests use the general tile.

For SM80 FA2 graph replay, each request whose prefix spans more than two
general KV tiles contributes `kv_heads * ceil(width * group / block_m)` long
CTAs. When their total exceeds the device's SM count, the planner selects
native attention to limit repeated prefix scans. This choice does not
increment the fallback counter. Eager execution keeps fusion to save kernel
launches, including after a graph refusal. Strict mode keeps eligible
launches fused in both modes.

The fused FA2 kernel rounds the normalized prefix output to the query dtype
and retains its FP32 log-sum-exp. Each beam computes private QK scores in
FP32. For pools of up to three positions, the kernel rounds the suffix
weights for multiplication by V, keeps the denominator in FP32 and rounds
the normalized suffix output before the FP32 log-sum-exp merge. This matches
the native FA2 rounding boundaries. Reduction order can still change output
bits. Larger pools use streaming FP32 updates after prefix normalization.

The SM90 FA3 path scans
the prefix with a fixed 64-by-128 WGMMA tile for BF16, head dimension 128,
two query heads per KV head and 16- or 64-token pages. Prefix K and V must have a unit
last stride, 16-byte aligned addresses and outer strides divisible by eight
elements. An eligible shape alone does not guarantee a fused launch.

The SM90 FA3 launcher bounds the number of prefix ranges using the packed
query geometry, page table capacity and GPU streaming multiprocessor count.
A limit of one compiles out the extra range handling. Otherwise a statically
unrolled loop reads the live lengths of up to eight requests on each replay.
Only lengths are shared across requests. Each thread block reads KV from its
own request and normalizes each range separately. It combines partial outputs
online using FP32 log-sum-exp (LSE) values and reuses one 32 KiB shared-memory
buffer for the 64-by-128 FP32 result. This happens inside the fused launch,
independently of the calibrated FA2 segmentation policy. Native FA3 can
distribute splits across thread blocks, so the reduction order and resulting
bits can differ.

The suffix consumes the normalized BF16 prefix output and its FP32 LSE on
chip. Four lanes reduce each private query-key dot product in FP32. The two
query heads for a beam share its KV addresses. For pools with up to three
positions, the kernel keeps the suffix normalizer in FP32, rounds the
unnormalized weights to BF16 before multiplying by V, and rounds the
normalized suffix output to BF16 before the LSE merge. With one position,
the suffix output is V directly. Larger pools update the prefix state one
token at a time in FP32. Each inactive position contributes zero K and V
and unit softmax mass. A negative Decode step contributes one such position.

A stage graph records the chosen launch configuration in its key. Generic
capture uses a tile that can replay changing prefix lengths and suffix steps.

`attention_config.flash_attn_version` affects segmentation; the
`gr.prefill_flash_attn_version` option is resolved for Prefill only. An
explicit FA2 still allows segmentation, while FA3 and FA4 suppress it and keep
their native splitting heuristics. Batch-invariant mode disables splitting.
The calibrated path requires plain paged FP16 or BF16 attention without
windows, ALiBi, softcap or sinks. See the
[startup configuration](../../configuration/README.md).

## Performance

Measure with the [Beam performance workload](../../benchmarking/throughput.md#controlled-beam-latency).
Keep the model, prompt, batch size, beam width and Prefill mode fixed across
runs, and record the revision, device, model dtype, runner, decode length,
warmup count and measured runs with the results. An earlier revision of this
page quoted packed-versus-fused latency numbers, but they could not be tied to
a revision in this checkout and were removed. See the
[benchmark acceptance policy](../../contributing/ci/benchmark_acceptance.md)
before treating a comparison as evidence.

## Validation

The [dispatch](../../../tests/v1/attention/test_beam_decode_dispatch.py),
[graph](../../../tests/v1/worker/test_beam_decode_graph.py) and
[startup](../../../tests/v1/worker/test_gr_startup.py) CPU tests exercise
policy, fallback, registry isolation and counters with simulated launches.
Real capture, numerical parity, recall and latency require GPU runs.

The [prefix planner](../../../tests/v1/attention/test_beam_prefix_policy.py),
[segmented attention](../../../tests/kernels/attention/test_beam_prefix_segmented_gpu.py)
and [suffix](../../../tests/kernels/attention/test_beam_short_suffix_gpu.py) tests
cover calibration, ragged prefixes, empty segments, replay, and parity with
packed FA2 and an independent dense reference.

## Source map

| File | Responsibility |
| --- | --- |
| [CUDA attention backend](../../../vllm_gr/v1/attention/backends/beam_attn_gpu.py) | Dispatches prefix and suffix work and checks fusion eligibility. |
| [Decode planner](../../../vllm_gr/v1/attention/backends/cuda/beam_decode_dispatch.py) | Chooses the attention plan and its graph variant. |
| [Decode statistics](../../../vllm_gr/v1/worker/cuda/beam_decode_stats.py) | Aggregates layer observations and completed stages. |
| [Fused decode launcher](../../../vllm_gr/v1/attention/backends/beam_fused_decode.py) | Builds the launch grid and selects the kernel for the resolved FA version. |
| [SM80 fused decode](../../../vllm_gr/v1/attention/backends/beam_fused_decode_sm80.py) | Implements the FA2 path in Triton on supported devices. |
| [SM90 fused decode](../../../vllm_gr/v1/attention/backends/beam_fused_decode_sm90.py) | Implements the Hopper FA3 path with Gluon and WGMMA. |
| [Prefix planner](../../../vllm_gr/v1/attention/backends/beam_prefix_policy.py) | Selects native or segmented prefix attention. |
| [Short-suffix kernels](../../../vllm_gr/v1/attention/backends/beam_short_suffix.py) | Dispatch to the fused Gluon kernel or the generic Triton merge. |
| [FA2-aligned suffix kernel](../../../vllm_gr/v1/attention/backends/beam_short_suffix_fa2.py) | Implements the Gluon path for eligible shapes. |
