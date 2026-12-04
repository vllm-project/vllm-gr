# Runtime patch inventory

This page records active patch IDs, ownership, installers, process roles and
the upstream assumption each hook protects. The
[machine inventory](patch_inventory.yaml) records native targets, activation
conditions, validation coverage and removal conditions. The
[upstream patch contract test](../../tests/contract/test_upstream_patch_contracts.py)
checks that the active IDs, ordering, scope and backend IDs match. See
[patch activation and maintenance](#activation-and-maintenance) for the
process lifecycle.

## Activation and maintenance

vLLM loads the GR general plugin in the processes that run inference. The
plugin discovers an independent GR platform, resolves ModelRunner defaults and
checks runtime compatibility. See the
[GR platform integration guide](module/platform_backend.md) for platform
selection and ownership.

| Process | Activation |
| --- | --- |
| Frontend | The frontend patch plan installs the GR configuration and request adapters before native engine construction. |
| EngineCore | EngineCore installs and verifies the dispatch and scheduling hooks, then checks actual Worker readiness before accepting requests. |
| Worker | The selected GR Worker constructs its ModelRunner subclass and installs the remaining compatibility hooks at the required lifecycle points. Model loading initializes runner-owned attention and constraints. |

Backend ownership identifies the shipped platform class responsible for a
hook. Its installer can run later, for example when a Worker initializes its
device or when native configuration becomes available. The patch modules
verify native bindings so repeated initialization can reuse existing wrappers.

The [CLI dispatch patch](../cli/README.md#enable-gr-dispatch) adds `--gr` to the
installed vLLM CLI, including the qualified Cambricon build. Apply it during
CLI installation. The runtime hooks below are installed during engine startup.

## Maintaining a patch

1. Update the [machine inventory](patch_inventory.yaml) and the
   [runtime patch inventory](#active-patches) together when
   changing a target, owner, activation or removal condition.
2. Check the native methods, descriptors, wire values and direct import
   bindings for the [supported runtime](../getting_started/installation.md#runtime-compatibility).
3. Run the [contract test](../../tests/contract/test_upstream_patch_contracts.py)
   and the validation listed for the changed hook. Retired IDs remain in the
   machine inventory for traceability. Benchmark-only shims belong to their
   benchmark and do not participate in production startup.

## Checked fields

| Field | Meaning |
| --- | --- |
| Scope and backend ID | `core` patches are owned by `vllm_gr`; `backend` patches are attributed to the shipped platform class that owns each inventoried hook. |
| Owner and installer | The module that owns the behavior and the callable that installs it. |
| Risk | `critical` hooks can change upstream control flow or wire values; `high` hooks change scheduling, loading or device setup; `medium` hooks are bounded adapters. |
| Process roles | Processes that must install or verify the hook. |

## Active patches

### GR-PATCH-000 — Runtime Plugin Activation

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/plugin.py`

Installer: `vllm_gr.platforms.install_gr_platform_on_worker` (attention seam)
and `vllm_gr.plugin.register` (runtime patch plan)

The plugin discovers an independent `current_gr_platform`. GR Worker
construction installs it as that worker process's `current_platform`, so
vLLM's native selector consults `GRPlatform.get_attn_backend_cls`, and writes
the engine's Beam intent into `attention_config.backend`. That field is part of
the selector cache key. `CUSTOM` is also vLLM's slot for separately registered
native backends, so the override answers `CUSTOM` with the Beam backend only
while vLLM builds an engine whose GR settings select it, read from the current
vLLM configuration; everything else defers to the vendor platform through
`super()`. The selector cache is not keyed on the engine, so it is cleared
when the GR Worker installs the platform and again when the GR model load
ends, whether or not the load succeeded. The installed platform must extend
the process's vendor platform, which is recorded for state vLLM caches per
platform class. Non-worker processes keep the vendor platform and the CUSTOM
registry is never claimed.

Risk: `high`; process roles: `main`, `engine_core`, `worker`

### GR-PATCH-003 — FlatLogprobs Fast Append Override

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/engine/logprobs_patch.py`

Installer: `vllm_gr.v1.engine.logprobs_patch.patch_flat_logprobs`

Risk: `medium`; process roles: `offline_frontend`, `api_server`

The frontend appends flattened log probabilities through the GR implementation
of the native fast-append method in
[logprobs_patch.py](../../vllm_gr/v1/engine/logprobs_patch.py).
Its arguments and the upstream flattened representation must stay compatible.
The patch test checks offsets, ranks, and decoded tokens for empty and nonempty
entries and omitted optional columns.

### GR-PATCH-004 — OpenAI Beam Serving Override

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/entrypoints/openai/serving_engine.py and protocol.py`

Installer: `vllm_gr.entrypoints.openai.beam_search_patch.patch_beam_search and patch_sampling`

Risk: `high`; process roles: `api_server`

The serving frontend adapts native OpenAI-compatible Beam requests to
grouped sessions. The startup verifier checks the Beam dispatch, Chat and
Completion sampling bindings and the Completion `vllm_xargs` schema for
integer lists. An incomplete binding or mismatched schema triggers repair.
See the [HTTP Beam contract](../serving/completions.md).

### GR-PATCH-005 — EngineArgs Configuration Override

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/engine/arg_utils.py`

Installer: `vllm_gr.engine.arg_utils.patch_create_engine_config`

GR finalization publishes the selected platform's Beam limits. Remote admission
uses that snapshot; local admission before publication queries the selected
platform. Device names do not select capabilities or default to CUDA.

Risk: `high`; process roles: `main`, `api_server`

GR serve and `GRLLM` pass a validated snapshot through native
`EngineArgs.additional_config`. The `create_engine_config` hook finalizes
platform settings, selects the native `worker_cls` unless explicitly specified,
and publishes compact Beam admission limits before Worker startup.

### GR-PATCH-007 — EngineCore Client and AsyncLLM Extensions

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/engine/core_client.py, core_client_patch.py, beam_session_client.py, and output_processor.py`

Installer: `vllm_gr.patch.install_engine_session_hooks`

Risk: `critical`; process roles: `main`, `api_server`

Client extensions submit a whole Beam session and route its wait, abort and
release operations. A rejected submission must preserve the identity that the
frontend uses to complete the request.

### GR-PATCH-008 — EngineCoreRequestType Extension

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/engine/wire.py`

Installer: `vllm_gr.v1.engine.wire.register_engine_core_request_types`

Risk: `critical`; process roles: `api_server`, `engine_core`

GR adds a wire discriminator for grouped session submission to the native
request type. An upstream enum value collision could send a valid message to
the wrong handler.

### GR-PATCH-009 — EngineCore Lifecycle and Socket Processing

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/engine/core.py, core_socket.py, engine_core_patch.py, hot_update.py, and worker_readiness.py`

Installer: `vllm_gr.v1.engine.engine_core_patch.apply_engine_core_request_patches`

The spawned GR entrypoint prepares the selected platform before capturing its
native EngineCore entrypoint and installing GR EngineCore hooks. This preserves
vendor startup hooks that run before the core constructor. The MLU platform
imports `vllm_mlu.mlu_hijack` first so GR can capture and call the Cambricon
`EngineCoreProc.run_engine_core` delegate.

MLU Beam readiness checks that the initialized EngineCore has a native
BatchQueue with at least two slots before accepting requests.

Risk: `critical`; process roles: `engine_core`

EngineCore admits grouped submissions and routes their terminal results and
retirement acknowledgements. Native socket dispatch and output collection must
keep ordinary requests progressing alongside GR work.

### GR-PATCH-010 — Scheduler Beam Override

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/core/sched/scheduler_patch.py and beam_async_scheduler.py`

Installer: `vllm_gr.v1.core.sched.scheduler_patch.apply_scheduler_patch`

The MLU Beam profile uses a scheduler subclass to wrap the vendor scheduling
pass with shared GR admission, dispatch metadata and retirement.

Risk: `critical`; process roles: `engine_core`

Scheduling attaches Beam stage and retirement metadata to native scheduler
outputs. Logical token accounting and outstanding worker receipts must agree
before the next owner can be admitted.

### GR-PATCH-022 — Prefix-cache hash memoization

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/core/kv_cache_utils.py`

Installer: `vllm_gr.v1.core.kv_cache_utils.apply_kv_hash_memo_patch`

The memo uses the original two-argument hash factory. A factory with
`num_hash_lookahead_tokens` keeps the native block hashing and EngineCore
factory bindings so the native runtime can preserve its hash semantics.

Risk: `high`; process roles: `engine_core`

Bounded per-process memoization avoids hashing identical prefix blocks and
prompts repeatedly. Reinstallation checks the wrappers and the EngineCore
binding that constructs the hasher.

### GR-PATCH-011 - CUDA array staging

Scope: `backend`; backend ID: `cuda`

Owner: `vllm_gr/v1/worker/cuda/numpy_staging.py`

Installer: `vllm_gr.v1.worker.cuda.numpy_staging.install_numpy_staging`

`CudaGRWorker` retains native V2 buffer objects and installs bulk NumPy staging.
The native Worker and Runner execution classes are unchanged; GR execution is
implemented by subclasses. The staging hook preserves asynchronous transfer
lifetime and handles received read-only arrays.

Risk: `high`; process roles: `gpu_worker`

### GR-PATCH-012 - Ascend stage projection updates

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_gr/v1/worker/npu/stage_projection.py`

Installer: `vllm_gr.v1.worker.npu.stage_projection.install_npu_stage_weight_update_hooks`

Weight-update wrappers are installed on `AscendGRWorker`. Model loading attaches
the fixed-address projection to each logits processor instance. Invalidation
precedes native weight writes; refresh follows finalization and synchronization.
Native NPU Worker and Runner execution classes are unchanged.

Risk: `high`; process roles: `npu_worker`

### GR-PATCH-015 — Sliced Vocabulary Projection

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/worker/sliced_logits_patch.py`

Installer: `vllm_gr.v1.worker.sliced_logits_patch.apply_sliced_logits_patch`

Runtime initialization imports the installer after the required Beam plan when
the selected platform enables `enable_sliced_logits_patch`. Full-logits
integrations can disable the installer and its imports.

Risk: `medium`; process roles: `worker`

The worker binds the loaded table's token window to each model's logits
processor. Processors without a window use native full-vocabulary projection.
Sliced projection also adapts log-probability collection. Head-derived caches
must stay valid across native weight reload.

### GR-PATCH-016 — NPU-aware Spawn Start Method

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_gr/platforms/ascend/spawn_patch.py`

Installer: `vllm_gr.platforms.ascend.spawn_patch.apply_npu_spawn_patch`

Risk: `medium`; process roles: `main`, `engine_core`

Ascend subprocesses must use a compatible start method when the parent has
initialized the device. The Ascend integration installs spawn protection before
native Worker initialization.

### GR-PATCH-018 — Ascend Penalties Warmup OOM Guard

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_gr/v1/worker/npu/startup_patch.py`

Installer: `vllm_gr.v1.worker.npu.startup_patch.apply_penalties_warmup_oom_guard`

Risk: `medium`; process roles: `npu_worker`

Ascend warmup can allocate penalty tensors that exceed available memory. The
[NPU startup hook](../../vllm_gr/v1/worker/npu/startup_patch.py) handles the
warmup allocation failure while preserving other execution errors.
The inventory lists no behavioural test for this guard.

### GR-PATCH-019 — Ascend additional_config Sanitizer

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_gr/platforms/ascend/config_patch.py`

Installer: `vllm_gr.platforms.ascend.config_patch.apply_engine_core_config_sanitizer and install_ascend_config_filter`

Risk: `high`; process roles: `main`, `engine_core`, `worker`

The [Ascend configuration patch](../../vllm_gr/platforms/ascend/config_patch.py)
retains GR settings while filtering keys passed to the native configuration
reader. Fresh EngineCore processes install the common plan before native
construction. Worker startup also refreshes the filter's native bindings.

### GR-PATCH-021 — Contiguous Beam Prefix KV

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_gr/v1/worker/npu/kv_layout_patch.py`

Installer: `vllm_gr.v1.worker.npu.kv_layout_patch.apply_npu_contiguous_kv_cache_patch`

Risk: `high`; process roles: `npu_worker`

The [NPU cache layout patch](../../vllm_gr/v1/worker/npu/kv_layout_patch.py)
lets eligible Ascend xllm Beam layers request contiguous prefix K/V at native
allocation. Attention row selection is a separate reader (`select_beam_rows`)
that checks layout, strides and format before using the paged block table.
An unsuitable layout keeps the gather path.

The contiguous Beam prefix policy accepts the exact `AscendBeamAttentionImpl`
class. Other implementations and subclasses retain native allocation policy.
This guard follows the Ascend backend selected through the native platform seam.

### GR-PATCH-023 — MLU additional_config Filter

Scope: `backend`; backend ID: `mlu`

Owner: `vllm_gr/platforms/mlu/config_patch.py`

Installer: `vllm_gr.platforms.mlu.config_patch.apply_mlu_config_patch`

The installer wraps `MluConfig.from_vllm_config` as a classmethod and marks
the wrapper so repeated installation reuses it. The strict Cambricon parser
receives a shallow copy of the engine config with `vllm_gr` and
`vllm_gr_limits` removed from `additional_config`. Other entries still receive
native validation. The live engine config retains the complete mapping for
GR validation. Platform preparation installs the filter before frontend and
EngineCore parsing. The Worker installs it before the vendor constructor.

Risk: `high`; process roles: `main`, `engine_core`, `worker`

### GR-PATCH-024 — MLU Prefill Graph Forward Scope

Scope: `backend`; backend ID: `mlu`

Owner: `vllm_gr/v1/worker/mlu/prefill_graph.py`

Installer: `vllm_gr.v1.worker.mlu.prefill_graph.MLUBeamPrefillGraph.wrap`

When GR Prefill graphs are enabled, the native runner prepares inputs, KV
slots and Attention metadata for each request. The wrapper captures or replays
the loaded model instance's forward only for a compatible shape and metadata
layout. Unsupported layouts run eagerly. The wrapper restores the original
forward on scope exit, including on an exception, before GR projects logits.
Native Decode scoring calls the same exact-layout graph machinery directly
under the private scratch KV scope in [GR-PATCH-025](#mlu-native-scoring-kv-binding).

Risk: `high`; process roles: `worker`

<a id="mlu-native-scoring-kv-binding"></a>

### GR-PATCH-025 — MLU Native Scoring KV Binding

Scope: `backend`; backend ID: `mlu`

Owner: `vllm_gr/v1/worker/mlu/native_decode.py`

Installer: `vllm_gr.v1.worker.mlu.native_decode.MLUNativeBeamDecode._cold_prefill`

Native cold scoring temporarily binds each loaded Attention layer's `kv_cache`
to GR-owned scratch pages. The scoring context supplies the corresponding
block tables and slots. This keeps the temporary score forward off the
scheduler's live KV pages. The context restores each original binding on
normal and exceptional exit. The [model failure test](../../tests/platforms/test_mlu_platform.py)
covers restoration. The binding can be removed when the native runner accepts
explicit cache buffers for a scoring forward.

Risk: `high`; process roles: `worker`

## Retired patches

Retired IDs stay in the YAML inventory for traceability. They have no active
installer and no entry in the checked list above.

| ID | Historical target | Why it was removed |
| --- | --- | --- |
| `GR-PATCH-006` | `OpenAIServingModels.__init__` | Legacy Catalog serving patch and its tests were removed; canonical V1 constraints load in the worker |
| `GR-PATCH-014` | `LMCache RequestTracker, ReqMeta, and LMCacheConnectorV1Impl` | Experimental LMCache integration removed; no supported version pin or vLLM 0.30 validation |
| `GR-PATCH-017` | `NPUWorker.profile_memory in vllm_ascend.worker.worker or vllm_ascend.worker.worker_v1` | Removal condition met by the 0.30 upgrade; vllm-ascend 0.30.0rc2 replaced profile_memory with log_memory_stats, which reads the two allocator counters directly, and the installer found no native method to wrap on that runtime |
| `GR-PATCH-020` | `vllm.config.ModelConfig.maybe_untie_word_embeddings` | Model-specific tied-embedding compatibility was retired with its deployment recipe |

| `GR-PATCH-002` | `NPUWorker.init_device` | Replaced by direct initialization in the `AscendGRWorker` subclass |
