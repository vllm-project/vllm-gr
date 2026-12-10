# GR platform integration

vLLM owns the native hardware platform. GR discovers a separate
`current_gr_platform`, following vLLM-Omni's combination of platform inheritance
and independent discovery. GR Worker processes run with the selected platform
as `vllm.platforms.current_platform`; the main and EngineCore processes keep the
vendor platform. The selected platform supplies configuration and implementation
choices; concrete Worker and ModelRunner subclasses own the engine's runtime
resources.

## Discovery

Discovery and the built-in probe table live in
[platforms/__init__.py](../../../vllm_gr/platforms/__init__.py). Installed
`vllm_gr.platform_plugins` entry points and built-ins expose zero-argument probes
returning a qualified platform class name or `None`. A probe can inspect the
native vLLM platform without importing its GR kernels or Worker.

| External matches | Built-in matches | Result |
| --- | --- | --- |
| One | Any | Select the external implementation, including on CUDA and Ascend. |
| More than one | Any | Fail with the matching plugin origins. |
| None | One | Select the built-in implementation. |
| None | More than one | Fail with an ambiguity. |
| None | None | Use `UnspecifiedGRPlatform` for imports; explicit GR initialization fails. |

Failures loading or executing a probe are logged. A malformed result,
incompatible selected class or constructor failure is an error, not a fallback.
The winning instance is cached under a lock. Spawned processes discover their
own platform; forked children clear the inherited cache and lock. Discovery is
outside token execution.

## Platform classes

[GRPlatform](../../../vllm_gr/platforms/interface.py) extends vLLM's `Platform`.
[CudaGRPlatform](../../../vllm_gr/platforms/cuda/platform.py) also inherits the
concrete native `CudaPlatform`; [AscendGRPlatform](../../../vllm_gr/platforms/npu/gr_platform.py)
also inherits the independent `AscendPlatform`. This reuses native hardware
methods while keeping GR-specific methods on the independent GR object.
[RocmGRPlatform](../../../vllm_gr/platforms/rocm/platform.py) inherits the native
`RocmPlatform`. ROCm tensors use CUDA placement, so it reuses the CUDA Worker,
graphs and constraint kernels. The settings the two platforms share live in
[`vllm_gr/platforms/cuda_family.py`](../../../vllm_gr/platforms/cuda_family.py), which
imports no vendor platform, so the ROCm platform loads on a build without vLLM's CUDA
extension. Its other differences live in
[`vllm_gr/platforms/rocm/`](../../../vllm_gr/platforms/rocm/). ModelRunner V2 is the
only runner it supports.

| Platform method | Responsibility |
| --- | --- |
| `get_gr_worker_cls()` | Return the Worker class path used for a GR engine. Explicit user Worker classes take precedence. |
| `check_environment()` | Validate the supported runtime before engine creation. |
| `prepare_gr_engine()` | Install necessary process compatibility hooks, such as Ascend allocator cleanup compatibility. |
| `check_and_update_gr_config(config)` | Validate and finalize GR device settings after native configuration. |
| `get_attn_backend_cls(...)` | Native platform seam: answer the Beam backend path for this engine's GR CUSTOM attention, defer to the vendor platform otherwise. |
| `get_beam_limits(config)` / `validate_gr_request(config, request)` | Advertise portable admission limits and enforce the platform's authoritative request policy. |
| `create_constraint_backend(...)` | Construct a worker-owned canonical operator when `constraint_table.backend=platform`. |
| `get_v1_prefill_graph_runner_cls()` | Supply the ModelRunner V1 Prefill graph runner; V2 owns its native graph integration. |

CUDA and Ascend reuse the canonical constraint loader. CUDA selects the
`cuda` implementation and Ascend supplies its own `platform` operator.
Algorithm selection follows platform selection.

## Configuration and ownership

```mermaid
flowchart TD
    N[vLLM native current_platform] --> P[Installed probes and built-in probes]
    P --> G[Cached current_gr_platform]
    G --> C[GR configuration hooks]
    C --> V[VllmConfig: GR settings, worker_cls, Beam limits]
    V --> E[Shared EngineCore and Beam scheduler]
    E --> W[Selected Worker subclass]
    W --> R[Concrete GR ModelRunner subclass]
    R --> A[Canonical constraints and graph resources]
    V --> B[Concrete Attention Backend]
    B --> I[Concrete Impl owns kernel calls]
    B --> M[Concrete MetadataBuilder]
    R --> S[Shared Beam stage and graph algorithms]
    R --> Q[Actual readiness report]
    Q --> E
```

`GRConfig` is the GR settings representation in
`VllmConfig.additional_config`. The native `parallel_config.worker_cls` selects
the Worker. Engine configuration publishes the selected platform's
`get_beam_limits(config)` result as the `vllm_gr_limits` mapping in
`additional_config`. This record lets a remote frontend enforce
portable budgets and capabilities without loading the device plugin. SID stage
vocabulary support is an explicit capability; a device name does not grant it.
EngineCore validates the
selected platform's device-specific request rules before allocating work.
Admission reads the published `vllm_gr_limits` snapshot on remote frontends.
Before publication, local callers ask the selected platform for its limits.
Missing snapshots never grant capabilities from a device name or default to
CUDA; a local caller without a supported integration fails discovery. Vendor
request hooks match the snapshot's platform class, not just its device type.

[v1/beam/admission.py](../../../vllm_gr/v1/beam/admission.py) owns `BeamLimits`
and the portable admission checks used by frontends and EngineCore.
[platforms/npu/gr_platform.py](../../../vllm_gr/platforms/npu/gr_platform.py)
owns Ascend-specific request validation and local KV geometry checks.

Both workers use the native 0.34 `_make_model_runner()` factory after device
initialization. CUDA constructs `CudaGRModelRunnerV2` for GR. The independent
Ascend Worker constructs its own `AscendModelRunner`, which owns Beam execution,
device inputs, graphs and model resources. Device initialization and workspace
allocation remain with each platform worker.

Loading a model initializes its canonical constraints and constructs each
Attention Impl through its selected Backend. The runner validates the actual
Backend/Impl pairs before publishing readiness. Failed loads unwind acquired
resources. Reload waits for the previous execute/sample dispatch to finish and
releases old resources before replacement. Separate runners own separate
state; the cached platform does not own an engine's models, tables or graphs.

Before serving, EngineCore gathers actual Worker reports. It checks the selected
platform, configured Worker class, runtime/plugin versions, GR settings,
constraint artifact, requested attention/decode selection, graph outcomes and
agreement across ranks. Positive native `max_model_len` reductions within the
configured limit are valid. Failed readiness shuts down the executor.

Attention backends identify themselves through vLLM's `full_cls_name()` method.
The Worker requires a `(module, qualname)` tuple of two non-empty strings before
recording the dotted backend name in its readiness report.

## Attention selection

A GR engine carries its Beam intent in the native `attention_config.backend`
field, which is part of vLLM's selector cache key. The GR Worker writes `CUSTOM`
there from the engine's GR settings and installs the selected platform as its
worker process's `current_platform`, so vLLM's native selector consults the
platform's `get_attn_backend_cls` (the public Platform contract). `CUSTOM` is
also vLLM's public slot for separately registered native backends, so the
backend argument alone cannot tell a GR engine from an ordinary one. The GR
override answers the Beam backend for `CUSTOM` only while vLLM is building an
engine whose GR settings select it. It reads that from the current
configuration, which vLLM sets for model construction, and defers to the vendor
platform through `super()` for everything else.

The selector cache does not key on the engine and vLLM offers no public way to
extend its key. An ordinary engine that uses the native `CUSTOM` slot would
therefore share one entry with a GR engine of the same attention geometry. Two
fences keep those entries apart: the GR Worker clears the cache before its
engine resolves attention, and the GR model load clears it again when it ends,
whether or not the load succeeded, so a later ordinary `CUSTOM` engine is not
answered with the Beam class. This relies on engines being constructed one at
a time in a process, which is also what vLLM's global current configuration
assumes.

The installed platform must extend the vendor platform of its process, and
the installation records that vendor platform: state vLLM caches per platform
class, such as the global graph pool, is read through the recorded vendor. A
GR platform found in the slot without that record is refused, because the
vendor platform it replaced is then unknown. The override names the upstream
parameters explicitly, and a contract test pins them, so a changed vLLM
signature fails loudly instead of leaving Beam silently unselected.

Engine creation validates the request and raises `ValueError` when an
explicit native attention backend, global or per attention kind, is combined
with GR CUSTOM attention. `auto` requests automatic selection and is not an
explicit native backend. The Worker re-checks the configuration it receives
and raises `RuntimeError`. The shared CUSTOM registry slot is never claimed,
and non-worker processes keep the vendor platform untouched.

On Ascend, a configured Beam width implies GR CUSTOM attention. The worker
selects its own `AscendAttentionBackend` for the GR model. The independent
runner supports GR Beam execution rather than ordinary generation.

## External platforms

A vendor package registers a probe:

```toml
[project.entry-points."vllm_gr.platform_plugins"]
my_accelerator = "my_gr_backend:probe"
```

```python
def probe():
    from vllm.platforms import current_platform
    if current_platform.device_type == "my_accelerator":
        return "my_gr_backend.platform.MyGRPlatform"
    return None
```

The class extends `GRPlatform` and may also inherit its vendor's native
`Platform`, as the built-ins do. Declare `native_platform_type` to validate
compatibility. A vendor reusing CUDA can subclass `CudaGRPlatform` and override
only the relevant methods. Plugins target a specific vllm-gr release;
compatibility is enforced structurally at discovery (a `GRPlatform` subclass,
a zero-argument probe, and the declared `native_platform_type`), not by a
version number.

Plugins override `get_v1_prefill_graph_runner_cls()` to select their ModelRunner
V1 Prefill implementation. The same hook applies to direct `GRPlatform`
subclasses and platforms that inherit a built-in implementation. ModelRunner V2
uses its native graph integration.

Plugins import the `get_beam_limits()` return type from its owning module:

```python
from vllm_gr.v1.beam.admission import BeamLimits
```

[v1/beam/admission.py](../../../vllm_gr/v1/beam/admission.py) defines this
dataclass, portable admission checks, and limit serialization.

Install the vendor's native vLLM platform and GR platform package in each engine
and worker environment. See the
[installation guide](../../getting_started/installation.md) for runtime setup.

## Runtime compatibility

[platforms/npu/runtime.py](../../../vllm_gr/platforms/npu/runtime.py) owns the
independent runtime checks and device-scoped Torch accelerator allocator
compatibility. The Ascend platform no longer needs vendor configuration,
spawn or KV allocation patches. See the
[runtime patch inventory](../runtime_patch_inventory.md#activation-and-maintenance)
for hook activation, ownership, and runtime compatibility constraints.

## Attention implementation families

For a GR engine, native `CUSTOM` selection calls `GRPlatform.get_attn_backend_cls`.
Each platform supplies `beam_attention_backend_cls`: CUDA selects
`CudaBeamAttentionBackend`; Ascend selects `AscendAttentionBackend`; ROCm selects
`RocmBeamAttentionBackend`, a CUDA backend subclass whose Impl rejects logits
soft-capping and whose KV blocks are 128 tokens (the CK paged kernel). A plugin
supplies its own qualified backend class path. A platform without
this declaration rejects GR CUSTOM instead of inheriting a built-in layout.

Each concrete backend implements vLLM's `get_impl_cls()` and `get_builder_cls()`.
The shared `BeamAttentionImpl` owns session validation, pool lookup, and Beam
versus ordinary attention routing. Its hooks delegate cache views, cache
writes, row selection, and attention calls to the concrete implementation.
Concrete Impls import their own kernels.

The Ascend backend owns Prefill and Decode metadata for its eager and graph
execution paths. It uses Torch-NPU attention for Prefill and xLLM XAttention
for Beam Decode.

CUDA dense-prefill selection lives in
[attention/backends/cuda/beam_attn.py](../../../vllm_gr/v1/attention/backends/cuda/beam_attn.py).
Ascend attention and its operator dispatch live in
[platforms/npu/attention.py](../../../vllm_gr/platforms/npu/attention.py) and
[platforms/npu/ops/xattention.py](../../../vllm_gr/platforms/npu/ops/xattention.py).

`BeamAttentionMetadata` contains shared batch geometry and Beam session state.
Concrete builders construct their own metadata types on ordinary builds, graph
capture, and block-table updates. `CudaBeamAttentionMetadata` owns FlashAttention
scheduling, split counts, and prefix-plan settings. The independent Ascend
runner builds its own metadata carrying Prefill FIA inputs, TND/BSND graph
state, and Decode suffix caches.
The shared tensor helpers build geometry only; CUDA's builder attaches and
caches its scheduler results after those tensors are ready.

Neither shared initialization nor shared routing reads a hardware name or
requires a FlashAttention version. Concrete Impls implement the cache-write and
attention hooks directly. CUDA checks its own kernel availability and resolves
FlashAttention versions before capture. Ascend uses its own explicit attention
implementation and operator binding.
A vendor can extend `BeamAttentionBackend` and supply its own native Impl and
Builder, including a shared `BeamAttentionImpl` subclass when Beam routing is
useful. A vendor can extend shared metadata and choose
it with its builder's `metadata_cls`, while reusing request segmentation and
tensor construction.

The Worker readiness RPC exposes `attention_implementations`, a list of
`{backend, impl, decode_mode}` records for the Beam layers actually loaded.
Backend names use vLLM's `AttentionBackend.full_cls_name()` contract, joined
as `module.qualname`. Impl names identify the actual loaded implementation class.
All ranks must agree on these records, including when the engine selects its
decode mode automatically.

GR CUSTOM requires a Beam backend for every decoder attention kind and at
least one Beam layer. Engine creation rejects explicit native backend overrides,
including entries in `attention_config.backend_per_kind`. For example, a hybrid
decoder cannot combine CUSTOM full attention with native sliding attention.
The Worker rechecks this policy before model construction. Its post-load check
rejects a native decoder, a Beam backend that returns the shared base Impl, or
a mismatched Impl. Independently selected native encoder and
cross-attention layers do not use Beam decoder KV and are excluded from this
post-load check. Clearing readiness does not close a module:
contexts, graph runners, and constraints retain ownership of their resources.
Ascend's graph capture context manager sets capture-scoped state and restores
it when capture ends.

Combination validation uses the native `supports_block_size()` capability, so
a plugin's kernel block-size declaration also controls GR selection. Unsupported
Ascend options, including attention sinks, fail before kernel imports and
layer initialization, including under optimized Python execution.

The shared `BeamAttentionContext` owns pool geometry, the session registry,
decision state, and common scratch buffers. `_create_beam_context` derives the
dimensions from the model and accepts an explicit context class and options.
It does not infer execution capabilities from the allocation device.

- CUDA runner paths select `CudaBeamAttentionContext`. It validates short-suffix
  attention and allocates stable all-layer pointer tables before graph capture.
  Whether short-suffix attention is enabled follows the platform capability
  `supports_short_suffix_attention` (CUDA `True`; ROCm `False`, since the fused kernel
  needs NVIDIA Gluon). The ROCm Impl takes
  [its own kernels](../../../vllm_gr/platforms/rocm/attention.py) as `_ops` (FA2 only,
  no sinks), and the shared GPU primitives take that FlashAttention's entry points as
  an `ops` argument.
- Ascend V2 owns its Beam state and prepares fixed-address Decode inputs
  in its native graph manager for XAttention.
- A plugin can supply its own context subclass and options while reusing shared
  pool/session allocation. Selecting an allocation device alone enables no
  backend-specific resources.

Shared graph diagnostics collect common CUDA counters and can delegate extra
fields to the runner's `gr_graph_runtime_stats` method. The Ascend V2 worker
reports graph shapes and fallbacks directly from the Beam runner.
