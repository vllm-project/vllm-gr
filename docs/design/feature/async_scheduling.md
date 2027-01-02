# Asynchronous scheduling

Each beam Decode consumes token IDs selected by the previous stage. EngineCore
can issue the next stage before the worker acknowledges the previous one, so
the CUDA worker prepares the next input layout while the GPU is still selecting
beams. Selected tokens stay on the device. CUDA and Ascend share the scheduler
but implement the handoff differently.

## Scheduling model

### Scheduler selection

With Beam enabled, GR selects `GRAsyncScheduler` for vLLM's standard
`AsyncScheduler`. Native FCFS and priority policies remain available.
Engines without Beam keep their native scheduler selection.

A platform that needs a vendor scheduling pass can return an importable,
module-level class from `GRPlatform.get_gr_scheduler_cls(native_scheduler_cls)`:

```python
class VendorGRScheduler(GRSchedulerMixin, VendorAsyncScheduler):
    pass
```

Return the same class for both `VendorAsyncScheduler` and `VendorGRScheduler`
so the EngineCore recheck is idempotent. Return `None` for other classes.
GR writes the path to an engine-local scheduler config. Keep the mixin first
and inherit its `schedule()` so GR admission wraps one vendor pass through
`super()`. Verify the vendor's queue, cancellation and completion behavior
before opting in. Undeclared custom schedulers fail at Beam startup.

### Batch ownership

The GR scheduler gives one fixed batch at a time ownership of native
scheduling. With the default FCFS policy, waiting batches are selected in
submission order. With the priority policy, the first request in each batch
sets its order by numeric priority, arrival time and request ID. Lower
priority values are selected first. While a batch owns execution, the native
scheduler can see and schedule only that batch's members: ordinary requests
are held back, and any allocation outside the owner raises. Up to two stages
of the owning batch can await acknowledgement. The scheduler selects waiting
batches when unpaused and can reconsider its selection until the first stage
is issued.

### Native request accounting

The native scheduler tracks one request per prompt and allocates paged KV for
the prompt plus every reserved Decode position in the first allocation. Prefill
selects the first token for each retained beam. Each subsequent Decode advances
the native request by one position while the worker evaluates that request's
surviving beams.

For a 128-token prompt and a three-token output, the reservation covers 130
positions: the prompt plus two Decode inputs. Cached prefix blocks count toward
that reservation. The scheduler rejects a batch whose full extent exceeds the
model context or the KV block pool, and rejects a native split of the batch or
a partial Prefill after generation has started.

## CUDA dispatch timeline

Preparing the layout for step *k+1* depends on the scheduled shape, and running
its forward depends on the tokens selected at step *k*. The figure follows two
nonterminal steps from left to right; arrows show dependencies. The status copy
uses its own stream.

![Swimlane timeline: the worker host prepares layout k+1 while the compute stream selects tokens for k, and the copy stream records status.](../../assets/async_scheduling_timeline.svg)

| Color | Meaning |
| --- | --- |
| Green | Execution context: worker host, compute stream or copy stream. |
| Pink | Sampling and token selection. |
| Orange | Host layout preparation and the next Decode. |
| Cyan | Status copy on its own stream. |

The CUDA ModelRunner V2 can update native request state as soon as the first
Decode layout is ready. Native Prefill builds a fresh `InputBatch` for every
step, so the native-output fence over Prefill inputs is a no-op. GR Decode
still reuses two pinned host slots and waits for a slot's previous H2D copy
when necessary before overwriting it.

## Ascend stage execution

One Ascend runner handles every stage of the batch. It samples its pending
forward before accepting another stage, returns a receipt to EngineCore and
keeps the selected token IDs on the NPU. Two prompts with input width three
advance one position each in the scheduler and produce six physical Decode
rows. See [Ascend Decode execution](npu_decode_execution.md).

## Completion and cancellation

![Beam session lifecycle: normal completion moves through Admitted, Owned, Issuing and Draining. Retirement follows confirmed release, with a separate cleanup step when needed. Dashed red paths show queued and active cancellation.](../../assets/async_scheduling_lifecycle.svg)

| Color or line | Meaning |
| --- | --- |
| Green | Admitted batch. |
| Pink | Ownership and release bookkeeping. |
| Orange | Stage issue or drain. |
| Cyan | Retired terminal state. |
| Dashed red | Cancellation path. |

EngineCore delivers the terminal result after issued stages drain and the
worker confirms release for the matching session and owner generation. On
Ascend, final sampling starts the device-to-host copy. When the consumer calls
[`get_output()`](../../../vllm_gr/platforms/npu/async_output.py), it waits for
the copy event, formats the result, releases the session and sets
`resources_released` in the receipt. If stages have drained but the worker
still owns resources, the scheduler issues a zero-token cleanup and waits for
its acknowledgement. The native member requests are then finished and
suppressed; the frontend-visible finish reason is synthesized as `LENGTH` on
success and `ERROR` on failure.

A queued cancellation can finish immediately. For an active cancellation, the
scheduler stops issuing stages, drains outstanding work, discards a late
success and releases the owner before admitting the next batch. See
[Beam state lifetime](../module/beam_state.md#streams-graphs-and-retirement).

## Hybrid Beam Prefill and Decode

After shared model validation, the platform declares the supported stages
and the GDN state owner independently. Ascend runs `prefill_only` with
`gdn_state_owner="session"` and fixed Prefill widths. Its runner binds one
group of 128-token full-attention pages and keeps recurrent state in each
session. Only native-owned GDN state requires the hybrid KV cache manager.

The Scheduler and Worker validate their local groups against the same
expected decoder IDs. `mapping.layers` is compact, so use
`mapping.get_layer(decoder_id)` for lookup. Unpaged layers return `None`.

### Native hybrid cache groups

The Scheduler and Worker each build a [BeamKVCacheMapping](../../../vllm_gr/v1/beam/kv_cache_mapping.py)
from their local vLLM `KVCacheConfig`. The mapping follows decoder indices
and the actual `AttentionSpec` and `MambaSpec` entries in each group.
For Gated DeltaNet (GDN), vLLM's `MambaStateShapeCalculator` determines
the expected convolution and recurrent state shapes, including convolution
axis order. The CUDA Worker checks the tensors against these entries and
the dtypes from `MambaStateDtypeCalculator` before making the pools available.
Each SSM slot must be contiguous and disjoint from the next. Backends that
use vLLM's `scatter_states` also require a 16-byte aligned starting offset
and stride between slots. Aligned padding between slots is valid.

Prefill produces the first output token. The native coordinator reserves
the prompt and `max_tokens - 1` lookahead tokens, including full-attention
pages crossed during Decode. Native metadata retains every group. Only the
full-attention block IDs appear in `GRStageMetadata.kv_blocks`.

With complete prompts, prefix caching disabled and no speculative decoding,
each prompt owns one stable slot in each GDN group. Each dispatch pins all
groups until its work completes. Native Prefill can reorder requests, so
the Worker matches the Host block tables by request ID and binds them in
the same order as the restored logits and full-attention block tables.

For batches that need Decode, including a single prompt, the Worker
uploads one contiguous int32 slot table during Prefill. Each row maps the prompts in
logical order to physical slots in one GDN group. All layers in that group
reuse the same row for both convolution and GDN throughout Decode.
The Decode kernels index the read-only FP32 recurrent matrices and BF16
convolution tails with the physical page strides, including any padding.
A sequence-first convolution cache only needs a view that swaps the last
two axes. No prompt state is copied or read back to the Host.

With [user-history reuse](../../configuration/README.md#user-history-reuse-for-qwen35-on-cuda),
native prefix caching is on and the last block of each GDN group holds the
final prompt state. A fresh `populate` Prefill exports the state at the aligned
history boundary into one extra block per GDN group, without splitting Prefill.

A repeated `populate` runs full Prefill. Admission and native allocation
budget for Decode lookahead and all checkpoint destinations. Both can evict
idle histories in LRU order, including the previous snapshot. Once allocation
succeeds, the adapter checks whether the same history version still has an
equal or longer checkpoint. If so, publication would discard the new export.
The adapter skips that export and pins the existing history through Worker
retirement. Success refreshes its LRU position without staging a replacement.

After successful allocation, the session records one immutable checkpoint plan.
It either exports new GDN states, retains a covering snapshot, or performs
`reuse` without writing history. Dense `populate` stages attention pages only.
The export plan fixes the request ID, aligned token offset and destination
block ID for each GDN group. Dispatch checks the native writes against that
plan. Staging uses the same plan even as the pins move to the pending history.
Both `reuse` and a `populate` that keeps the saved snapshot expect no exports.

Each new GDN destination has two references. The native scheduler owns one
for the step. Before it schedules the release, the adapter verifies that
the native pending entries and returned `retained_blocks` contain each
reserved block exactly once, in any order. Collection must consume the
request's registrations. The adapter removes any leftovers so the next
step cannot free them again. On mismatch, only fresh detached destinations
with a live step reference go to the native release fence. A destination
already rolled back has only its session reference. These blocks are
private until collection. Copy-on-write references are independent.

The session owns the other reference through `ReservedCheckpoints`.
A successful Prefill receipt moves it into `StagedHistory` along with the
attention pages. Publication transfers that snapshot to the directory after
Worker retirement. A repeated write can instead hold `RetainedHistory`, a
temporary pin on an existing directory entry. Cleanup releases only the
references the session still owns, including on failure or cancellation.

Before taking a dispatch lease, the Scheduler checks that the managed
Prefill is the only request in the native step. A mixed step violates
scheduling isolation. The Scheduler rejects it without clearing another
request's writes or recording a dispatch.

For an isolated Prefill, a checkpoint mismatch clears all writes and fails
the session with `user_kv_checkpoint`. Native scheduling has already advanced
the request, so the Prefill still runs with a lease on every KV group.
Its receipt releases those leases without staging history or starting
Decode. Retirement releases the remaining session pins. A rejected write
cannot replace a saved snapshot, but memory pressure may already have
evicted that snapshot during admission or allocation, before validation.

After a successful `populate` session with a new export,
[UserKVCache](../../../vllm_gr/v1/core/user_kv_cache.py) publishes the
checkpoints together with the attention pages. A `reuse` Prefill
gets both through native block lookup, and native copy-on-write protects a
partly filled last page. Decode skips native allocation, because growth would
retire the prompt states that OneLA reads. Beam requests never publish native
block hashes, since their GDN blocks do not follow Decode.

[OneLA](../../../vllm_gr/v1/worker/cuda/onela_backend.py) replaces only
the GDN core in the current Decode forward context. Projections, gating,
normalization and the MLP stay in the model. Full attention uses the Beam
prefix and suffix pools. Dynamic selection returns the same prompt-local
parents used to gather the suffix K/V. Before the next Decode, the Worker
resolves these parents once into the first `step` entries of each path in a
shared `[batch, max_width, max_decode_steps - 2]` buffer. Each layer reads a
view of the current input width. The history keeps its capacity stride, so
a child can still read a high-index parent after the beam shrinks. Each
write marks unused slots invalid to exclude stale rows after expansion.
Paths exclude the Prefill root.
Parent indices are local to a prompt. If a live branch points to an
unwritten row, OneLA masks the branch and sets the error
code for that prompt on the device. The Beam API returns one failure
for the entire batch if any prompt reports an error.

The Worker validates the native pages and history at KV binding, the
prompt slots at Prefill and the shared paths once per Decode step.
During eager execution and graph capture, each layer checks its live
projections, weights and output. Replay runs the captured GPU operations
without repeating those Python checks. Convolution reads only the resolved
prefix of the preallocated history.

For multi-token hybrid deployments, model loading reserves the OneLA
workspace and one Beam attention context before KV memory profiling.
Both use the prewarmed postprocess capacity, the largest configured
prompt count within the scheduler's sequence limit. Only full-attention
layers receive suffix K/V pools. KV initialization validates both allocations
against the model and the native cache groups before publishing the
context and layer indices. Replacing the native cache invalidates the
bindings and prompt views. After the previous owner drains, a new
binding can reuse the same model-owned storage. Uniform models and
single-token deployments keep their usual context initialization.

Each GDN layer stores BF16 raw convolution inputs and FP32 decay, delta
and normalized key records. Each field is contiguous in step, request,
Beam and feature order. The capacity is `max_decode_steps - 2` records per
Beam for multi-token deployments. The final Decode writes no record.
At model load, OneLA builds compact views of the same buffers for each
admitted prompt count. The step stride follows the live prompt count.
These views hold no request IDs, native cache bindings or execution
progress. Only the current stage owner can use the workspace. Retirement
drops the prompt bindings after the Worker and output consumers drain.

For each admitted Decode dispatch the CUDA runner shares one immutable
execution view across input preparation, device binding and sampling.
Fixed-width steps in a session also reuse the attention batch and its
reshaped KV pool views. Each step still uploads its own block IDs and
lengths and receives a fresh metadata object. Release and rebinding drop
the batch reference.

### Hybrid Decode CUDA graphs

With [Decode graphs enabled](../../configuration/README.md#qwen35-text-beam-search-on-cuda),
the CUDA V2 runner uses the same Beam graph registry as OneRec. At startup
it retains one forward graph per successfully captured batch size and Decode
input width. Capture uses masked lanes and empty prompt bindings. Each batch
that needs Decode fills the slot table before [Prefill](cuda_prefill_graph.md#hybrid-beam-prefill).
The addresses stay fixed
across batches, while the slot IDs follow the current prompt order.

Parent resolution runs outside the graph. It writes the current step and
the request's history limit (`max_tokens - 2`) to two device integers in
the workspace. Convolution and GDN use the step to read live ancestors.
GDN also checks the limit before appending a record. For example, a
three-token request with equal input widths replays the same graph twice.
The first Decode writes
one record per active beam. The second reads that record and skips the
write, even if the workspace has spare capacity. A two-token deployment
needs no history records. The LM head, Beam selection and output processing
remain outside the captured forward.

The existing startup fallback policy applies per shape. Replay checks
that the captured runtime, inputs and OneLA workspace are still bound.
A missing graph after successful capture is an error.

## Configuration

Use the [asynchronous scheduling settings and token budgets](../../configuration/README.md#asynchronous-scheduling).

## Performance

Use the [Beam performance workload](../../benchmarking/throughput.md#controlled-beam-latency) to
measure a specific scheduler revision. Keep the model, prompt, batch size,
beam width and Prefill mode fixed across runs. The workload reports JSON
timings and does not emit a timeline; use an external profiler to check whether
host preparation overlaps the previous GPU stage.

## Validation

The [OneRec scheduler system test](../../../tests/e2e/test_onerec_scheduler_gpu.py)
covers offline and online execution on CUDA ModelRunner V2, including retirement
at result delivery. On Ascend, the
[stage tests](../../../tests/ascend/test_gr_stage.py) check session ownership
and constraint leases. The [output tests](../../../tests/ascend/test_async_output.py)
check that retirement drains pending output exactly once. The
[dynamic-width test](../../../tests/e2e/test_dynamic_beam_npu.py) covers eager
and graph execution.

## Source map

| File | Responsibility |
| --- | --- |
| [GR scheduler](../../../vllm_gr/v1/core/sched/beam_async_scheduler.py) | Stage issue, ownership filtering, acknowledgements and retirement. |
| [CUDA stage runner](../../../vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py) | Orders device work and status copies. |
| [CUDA hooks](../../../vllm_gr/v1/worker/cuda/v2/gpu_beam_stage_runner_v2.py) | Native Prefill builds a fresh `InputBatch`, so the Prefill fence is a no-op; GR Decode reuses pinned host slots. |
| [Ascend Beam runner](../../../vllm_gr/platforms/npu/beam_runner.py) | Executes and samples a pending stage. |

[Beam batch execution](beam_batch_execution.md#validation-boundaries) defines
admission. The [constraint-table example](../../configuration/constraint_tables.md#configure-the-engine) shows
a complete request.
