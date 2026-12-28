# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker-owned input storage, graph bindings and Decode startup for ModelRunner V2."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from vllm_gr.models.beam_model_spec import (
    BeamModelSpec,
    FullAttentionLayerSpec,
    GDNLayerSpec,
)
from vllm_gr.v1.beam.admission import beam_execution_batch_limit, beam_limits
from vllm_gr.v1.beam.kv_cache_mapping import BeamKVCacheMapping
from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeGraph
from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
    BeamPostprocessWorkspace,
    BeamPostprocessWorkspaceKey,
)
from vllm_gr.v1.worker.cuda.gr_inputs import GRInputBuffers


class V2InputBuffers(GRInputBuffers):
    """Keep model inputs at fixed addresses across V2 batch-size changes."""

    def __init__(
        self,
        width: int,
        max_model_len: int,
        block_size: int,
        device: torch.device | str,
        *,
        max_batch: int,
    ) -> None:
        super().__init__(width, max_model_len, block_size, device, max_batch=max_batch)
        rows = max_batch * width
        self.input_ids = torch.empty(rows, dtype=torch.int32, device=device)
        self.positions = torch.empty(rows, dtype=torch.int64, device=device)
        self.slots = torch.full((rows,), -1, dtype=torch.int64, device=device)
        self.execution_mask = torch.empty(rows, dtype=torch.bool, device=device)


@dataclass
class V2RuntimeState:
    """One generation of Worker-owned fixed inputs and capture records.

    Replacing this object invalidates borrowed graph bindings. Stage owners,
    shared graph registries, contexts/workspaces and model head caches retain
    their own allocation and retirement rules.
    """

    inputs: V2InputBuffers | None = None
    startup_failures: dict[int, str] | None = None
    runtime_failures: dict[tuple[int, ...], str] = field(default_factory=dict)
    capture_failed: bool = False
    capture_error: str | None = None
    graphs_discarded: bool = False


def get_v2_runtime(worker: Any) -> V2RuntimeState:
    """Obtain the current generation; storage remains lazily allocated."""
    runtime = getattr(worker, "_gr_v2_runtime", None)
    if runtime is None:
        runtime = V2RuntimeState()
        worker._gr_v2_runtime = runtime
    return cast(V2RuntimeState, runtime)


def _validate_gdn_ssm_layout(state: torch.Tensor, prefill_backend: str | None, name: str) -> None:
    # Native pages can include padding between slots. Each slot holds one dense state.
    slot = state[0]
    if not slot.is_contiguous() or state.stride(0) < slot.numel():
        raise ValueError(f"Invalid CUDA GDN ssm_state slot layout for {name}")
    # FlashInfer updates the pool in place. Other vLLM GDN prefill backends
    # call scatter_states, which requires 16-byte alignment for every row.
    if prefill_backend != "flashinfer" and (
        state.storage_offset() * state.element_size() % 16
        or state.stride(0) * state.element_size() % 16
    ):
        raise ValueError(f"CUDA GDN ssm_state requires 16-byte alignment for {name}")


def _hybrid_workspace(runner: Any) -> BeamPostprocessWorkspace:
    from vllm_gr.config import resolve_candidate_width
    from vllm_gr.v1.worker.gr_context import _get_gr_config, runner_logits_dtype

    cfg = _get_gr_config(runner)
    pool = getattr(runner, "_beam_postprocess_workspaces", None)
    if pool is None or cfg.beam_max_width is None:
        raise ValueError("Hybrid Beam requires a prewarmed postprocess workspace")
    key = BeamPostprocessWorkspaceKey(
        cfg.beam_max_width, resolve_candidate_width(cfg), runner_logits_dtype(runner)
    )
    workspace: BeamPostprocessWorkspace = pool.require(key)
    if workspace.max_decode_steps != cfg.beam_max_decode_steps or workspace.device != runner.device:
        raise ValueError("Hybrid Beam workspace capacity or device changed")
    return workspace


def reserve_hybrid_decode_storage(runner: Any) -> int:
    """Reserve both kinds of suffix storage before native KV memory profiling."""
    from vllm_gr.models import get_beam_model_spec
    from vllm_gr.v1.attention.backends.cuda.context import create_beam_context
    from vllm_gr.v1.worker.gr_context import _get_gr_config

    cfg = _get_gr_config(runner)
    if cfg.beam_max_decode_steps == 1:
        return 0

    from vllm_gr.v1.worker.cuda.onela_backend import OneLAWorkspace

    workspace = _hybrid_workspace(runner)
    spec = get_beam_model_spec(runner.model_config)
    storage = OneLAWorkspace(
        spec,
        workspace.key.beam_width,
        workspace.max_decode_steps,
        workspace.device,
        max_batch=workspace.max_batch,
    )
    # There is no native KV mapping yet. Only full-attention layers own K/V pools.
    context = create_beam_context(
        runner,
        cfg,
        max_batch=workspace.max_batch,
        num_full_attention_layers=sum(isinstance(x, FullAttentionLayerSpec) for x in spec.layers),
    )
    runner._gr_onela_workspace = storage
    runner._gr_hybrid_beam_context = context
    return int(storage.device_memory_bytes + context.device_memory_bytes)


def _validate_hybrid_decode_storage(runner: Any, spec: BeamModelSpec, num_layers: int) -> None:
    from vllm_gr.v1.worker.cuda.beam_search_runner import BeamSearchRunner

    workspace = _hybrid_workspace(runner)
    context = getattr(runner, "_gr_hybrid_beam_context", None)
    storage = getattr(runner, "_gr_onela_workspace", None)
    width, steps = workspace.key.beam_width, workspace.max_decode_steps
    model = runner.model_config
    pool_shape = (
        workspace.max_batch,
        width,
        model.get_num_kv_heads(runner.parallel_config),
        steps,
        model.get_head_size(),
    )
    if (
        context is None
        or storage is None
        or context.max_batch != workspace.max_batch
        or context.max_beams != width
        or context.max_decode_steps != steps
        or len(context.pools) != num_layers
        or context.pools[0].unshared_key.shape != pool_shape
        or context.pools[0].unshared_key.dtype != model.dtype
        or context.pools[0].unshared_key.device != runner.device
    ):
        raise ValueError("Hybrid Beam requires matching preallocated Decode storage")
    BeamSearchRunner.validate_resources(
        context, workspace, beam_width=width, max_new_tokens=steps, kv_slot=workspace.max_batch - 1
    )
    storage.validate(
        spec, max_batch=workspace.max_batch, width=width, max_tokens=steps, device=runner.device
    )


def bind_beam_kv_cache(runner: Any, model_spec: BeamModelSpec, mapping: BeamKVCacheMapping) -> None:
    """Check the native CUDA views before publishing any Beam pool indices."""
    from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend

    from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionImpl

    decode = beam_limits(runner.vllm_config).execution_mode == "hybrid_decode"
    if decode:
        _validate_hybrid_decode_storage(runner, model_spec, len(mapping.full_attention_layer_names))

    kv_cache_config = runner.kv_cache_config
    num_blocks = kv_cache_config.num_blocks
    if num_blocks <= 0:
        raise ValueError("Hybrid Beam requires a nonempty device KV cache")
    model_config = runner.model_config
    cache_config = runner.cache_config
    # GR sizes every pool from the model-wide getters. Check the layer
    # implementations against the same values before assigning any indices.
    pool_shape = (
        model_config.get_num_attention_heads(runner.parallel_config),
        model_config.get_num_kv_heads(runner.parallel_config),
        model_config.get_head_size(),
    )
    state_dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        model_config.dtype,
        cache_config.mamba_cache_dtype,
        cache_config.mamba_ssm_cache_dtype,
    )
    layers = runner.compilation_config.static_forward_context
    for entry in mapping.layers:
        name = entry.layer_name
        layer = layers.get(name)
        layer_spec = model_spec.layers[entry.layer_idx]
        group = kv_cache_config.kv_cache_groups[entry.kv_cache_group_id]
        spec = group.kv_cache_specs[name]
        kv_cache = getattr(layer, "kv_cache", None)
        if isinstance(layer_spec, FullAttentionLayerSpec):
            impl = getattr(layer, "impl", None)
            # The admitted single-rank CUDA backend uses [blocks, heads, tokens, K+V].
            kv_shape = (
                num_blocks,
                spec.num_kv_heads,
                group.block_size,
                spec.head_size + spec.head_size_v,
            )
            if (
                not isinstance(impl, CudaBeamAttentionImpl)
                or impl.sliding_window != (-1, -1)
                or (impl.num_heads, impl.num_kv_heads, impl.head_size) != pool_shape
                or impl.num_heads != layer_spec.total_num_attention_heads
                or impl.num_kv_heads != spec.num_kv_heads
                or impl.head_size != spec.head_size
                or spec.dtype != torch.bfloat16
                or not isinstance(kv_cache, torch.Tensor)
                or kv_cache.shape != kv_shape
                or kv_cache.dtype != spec.dtype
                or kv_cache.device != runner.device
                or kv_cache.stride(-1) != 1
            ):
                raise ValueError(f"Invalid CUDA Beam attention or KV cache for {name}")
        elif isinstance(layer_spec, GDNLayerSpec):
            backend = (
                layer.get_attn_backend() if isinstance(layer, GatedDeltaNetAttention) else None
            )
            if (
                not isinstance(backend, type)
                or not issubclass(backend, GDNAttentionBackend)
                or not isinstance(kv_cache, tuple)
                or len(kv_cache) != 2
                or spec.dtypes != state_dtypes
            ):
                raise ValueError(f"Invalid native CUDA GDN attention or state for {name}")
            if decode and (
                layer.activation != "silu"
                or layer.gqa_interleaved_layout
                or layer.beta_scale != 1.0
            ):
                raise ValueError(
                    f"OneLA requires SiLU and standard Qwen3.5 GDN projections for {name}"
                )
            conv_state, ssm_state = kv_cache
            for component, state, shape, dtype in zip(
                ("conv_state", "ssm_state"),
                (conv_state, ssm_state),
                spec.shapes,
                spec.dtypes,
                strict=True,
            ):
                if (
                    not isinstance(state, torch.Tensor)
                    or state.shape != (num_blocks, *shape)
                    or state.dtype != dtype
                    or state.device != runner.device
                    or state.stride(-1) != 1
                ):
                    raise ValueError(f"Invalid CUDA GDN {component} for {name}")
            _validate_gdn_ssm_layout(ssm_state, getattr(layer, "gdn_prefill_backend", None), name)
        else:
            raise ValueError(f"Unsupported Beam layer for {name}")

    for pool_index, name in enumerate(mapping.full_attention_layer_names):
        layers[name]._beam_pool_index = pool_index
    if decode:
        runner._beam_context = runner._gr_hybrid_beam_context
    runner._gr_beam_kv_cache_mapping = mapping


class V2BeamDecodeGraph(BeamDecodeGraph):
    """Reject replay after replacement of V2's captured storage or model."""

    def __init__(self, worker: Any, width: int) -> None:
        super().__init__(worker, width)
        self.input_buffers: V2InputBuffers | None = None
        self.runtime: V2RuntimeState | None = None

    def _check_context(self) -> None:
        super()._check_context()
        self._check_runtime_binding()

    def _check_runtime_binding(self) -> None:
        runtime = getattr(self.worker, "_gr_v2_runtime", None)
        if runtime is None or runtime is not self.runtime:
            raise RuntimeError("Beam graph runtime generation changed after capture")
        if self.input_buffers is not runtime.inputs:
            raise RuntimeError("Beam graph input storage changed after capture")
        if self.worker.model is not self.original_model and self.worker.model is not self.wrapper:
            raise RuntimeError("Beam graph model changed after capture")

    def capture(self, forward: Callable[[bool], Any], *, persistent_install: bool) -> None:
        if self.runtime is None:
            self.runtime = get_v2_runtime(self.worker)
            self.input_buffers = self.runtime.inputs
        # Selecting an uncaptured shape must not rebind a graph registry whose
        # other shapes still borrow a previous generation, input set or model.
        self._check_runtime_binding()
        super().capture(forward, persistent_install=persistent_install)


def _require_released_v2_runtime(runner: Any) -> None:
    """Check the lifecycle caller's drain proof without waiting or cancelling.

    Worker RPC serialization prevents new dispatch admission during teardown.
    GPUBeamStageRunner.release closes only after Beam end_session synchronizes
    its last work and final consumer event. Host output slots must also be free.
    Fused terminal release keeps its drain proof incomplete through native
    request cleanup, even after the GPU owner has closed.
    """
    owners = [getattr(runner, "_gr_gpu_stage_runner", None)]
    owners.extend(getattr(runner, "_gr_gpu_stage_runner_cache", {}).values())
    retirement = getattr(runner, "_gr_retirement_output", None)
    if retirement is not None:
        owners.append(retirement.owner)
        if retirement._output is None:
            raise RuntimeError("V2 runtime cleanup requires retirement output-consumer drain")
    seen: set[int] = set()
    for owner in owners:
        if owner is None or id(owner) in seen:
            continue
        seen.add(id(owner))
        with owner.control_lock:
            if not owner.closed or owner.pending is not None or any(owner.control_busy):
                raise RuntimeError("V2 runtime cleanup requires dispatch and output-consumer drain")
            if owner.terminal_cleanup_pending:
                raise RuntimeError("V2 runtime cleanup requires completed terminal native cleanup")
    context = getattr(runner, "_beam_context", None)
    pool = getattr(runner, "_beam_postprocess_workspaces", None)
    if (
        getattr(context, "_gr_execution_owner", None) is not None
        or bool(getattr(getattr(context, "registry", None), "num_active_sessions", 0))
        or (
            pool is not None
            and any(pool.require(key).execution_owner is not None for key in pool.keys)
        )
    ):
        raise RuntimeError("V2 runtime cleanup requires released Beam context and workspace")


def close_v2_model_runtime(runner: Any) -> None:
    """Release model bindings only on reload, failed model load or shutdown."""
    close_v2_runtime(runner)
    if hasattr(runner, "_gr_onela_workspace"):
        del runner._gr_onela_workspace
    if hasattr(runner, "_gr_hybrid_beam_context"):
        del runner._gr_hybrid_beam_context
    for processor in getattr(runner, "_gr_vocab_slice_processors", ()):
        processor._gr_vocab_slice = None
    setattr(runner, "_gr_vocab_slice_processors", ())


def close_v2_runtime(runner: Any) -> None:
    """Retire a drained graph generation while keeping model-owned projection bindings.

    Startup profiling and the serialized lifecycle caller must stop dispatches
    and consume receipts first. This does not drain, cancel or add a GPU fence;
    a live borrower is rejected before any runtime reference is changed.
    Weight-only updates keep their existing model-owned cache refresh path.
    """
    from vllm_gr.v1.worker.cuda.head_projection import close_head_slice_workspace
    from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
        uninstall_prefill_graph_manager_v2,
    )

    _require_released_v2_runtime(runner)
    mapping = getattr(runner, "_gr_beam_kv_cache_mapping", None)
    if mapping is not None:
        layers = runner.compilation_config.static_forward_context
        for name in mapping.full_attention_layer_names:
            layer = layers.get(name)
            if hasattr(layer, "_beam_pool_index"):
                del layer._beam_pool_index
        del runner._gr_beam_kv_cache_mapping
        if hasattr(runner, "_beam_context"):
            del runner._beam_context
    close_head_slice_workspace(runner)
    uninstall_prefill_graph_manager_v2(runner)
    graph = getattr(runner, "_beam_decode_graph", None)
    if graph is not None:
        graph.uninstall()
        graph.clear()
        runner._beam_decode_graph = None
    pool = getattr(runner, "_beam_postprocess_workspaces", None)
    if pool is not None:
        for key in pool.keys:
            pool.require(key).radix_graphs.clear()
    for name in (
        "_gr_v2_runtime",
        "_gr_gpu_stage_runner",
        "_gr_gpu_stage_runner_cache",
        "_gr_gpu_stage_runner_cache_key",
        "_gr_retirement_output",
    ):
        if hasattr(runner, name):
            delattr(runner, name)


def startup_decode_batches(worker: Any) -> tuple[int, ...]:
    """Use the same Decode shapes during graph profiling and final capture."""
    from vllm_gr.v1.worker.gr_context import _get_gr_config
    from vllm_gr.v1.worker.gr_startup import _capture_enabled

    cfg = _get_gr_config(worker)
    if cfg.beam_max_width is None or not _capture_enabled(worker):
        return ()
    max_reqs = beam_execution_batch_limit(worker.vllm_config.scheduler_config)
    return tuple(batch for batch in cfg.deployment.beam_batch_sizes if batch <= max_reqs)


def capture_multibatch_forward(
    worker: Any, *, allow_eager_fallback: bool = True, profile_only: bool = False
) -> bool:
    """Publish configured V2 Decode shapes, with shape-local fallback."""
    from vllm_gr.v1.worker.cuda.gpu_stage_hooks import validate_stage_hooks_type
    from vllm_gr.v1.worker.cuda.stage_capture import _capture_batches
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2
    from vllm_gr.v1.worker.gr_context import _get_gr_config

    with torch.inference_mode():
        batches = startup_decode_batches(worker)
        if not batches:
            return False
        runtime = get_v2_runtime(worker)
        if runtime.startup_failures is not None:
            width = _get_gr_config(worker).beam_max_width
            owner = getattr(worker, "_gr_gpu_stage_runner", None)
            if owner is None or not owner.closed:
                raise RuntimeError(
                    "Asynchronous scheduling startup encountered an incomplete capture state"
                )
            validate_stage_hooks_type(owner.hooks, CudaStageHooksV2)
            graph = getattr(worker, "_beam_decode_graph", None)
            for batch in batches:
                if batch not in runtime.startup_failures and (
                    graph is None or not graph.select(batch, width).ready
                ):
                    raise RuntimeError("Published Decode graph is not ready")
            return len(runtime.startup_failures) < len(batches)
        if getattr(worker, "_gr_gpu_stage_runner", None) is not None:
            raise RuntimeError(
                "Asynchronous scheduling startup encountered an incomplete capture state"
            )
        failures = _capture_batches(
            worker,
            batches,
            hooks_type=CudaStageHooksV2,
            allow_eager_fallback=allow_eager_fallback,
            log_radix_summary=not profile_only,
        )
        runtime.startup_failures = failures
        runtime.capture_failed = len(failures) == len(batches)
        runtime.capture_error = next(iter(failures.values()), None)
        return len(failures) < len(batches)
