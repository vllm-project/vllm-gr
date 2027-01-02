# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker-owned input storage, graph bindings and Decode startup for ModelRunner V2."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from vllm_gr.v1.beam.admission import beam_execution_batch_limit
from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeGraph
from vllm_gr.v1.worker.cuda.gr_inputs import GRInputBuffers
from vllm_gr.v1.worker.cuda.stage_capture import CaptureRefusal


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
    startup_max_width: int | None = None
    startup_shape_failures: dict[tuple[int, int], CaptureRefusal] = field(default_factory=dict)
    runtime_failures: dict[tuple[int, ...], CaptureRefusal] = field(default_factory=dict)
    capture_failed: bool = False
    graphs_discarded: bool = False

    @property
    def startup_failures(self) -> dict[int, str] | None:
        """Expose peak-width diagnostics in deployment order after startup."""
        if self.startup_max_width is None:
            return None
        return {
            batch: refusal.reason
            for (batch, width), refusal in self.startup_shape_failures.items()
            if width == self.startup_max_width
        }

    @property
    def capture_error(self) -> str | None:
        first = next(iter(self.startup_shape_failures.values()), None)
        return first.reason if first else None

    @property
    def deferred_widths(self) -> set[int]:
        return {
            width
            for (_, width), refusal in self.startup_shape_failures.items()
            if refusal.stream_unavailable
        }

    def startup_refusal(self, batch: int, width: int, bucket: int) -> CaptureRefusal | None:
        refusal = self.startup_shape_failures.get((batch, width))
        # Stream availability belongs to the exact signature. An unsupported
        # startup operation still disables every prefix for this shape.
        if bucket and refusal is not None and refusal.stream_unavailable:
            return None
        return refusal

    def discard_graphs(self) -> None:
        # Replaced buffers invalidate runtime refusals. Startup reservations
        # remain visible until their own bucket-zero capture succeeds.
        self.graphs_discarded = True
        self.runtime_failures.clear()


def get_v2_runtime(worker: Any) -> V2RuntimeState:
    """Obtain the current generation; storage remains lazily allocated."""
    runtime = getattr(worker, "_gr_v2_runtime", None)
    if runtime is None:
        runtime = V2RuntimeState()
        worker._gr_v2_runtime = runtime
    return cast(V2RuntimeState, runtime)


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
    # Graph profiling reuses this pool, but even a same-shape model load
    # must allocate and account for its own projection buffers.
    pool = getattr(runner, "_beam_postprocess_workspaces", None)
    if pool is not None:
        for key in pool.keys:
            workspace = pool.require(key)
            workspace.transposed_head = None
            workspace.decode_logits = None
        del runner._beam_postprocess_workspaces
    head = getattr(getattr(runner, "model", None), "lm_head", None)
    if head is not None and hasattr(head, "_gr_unconstrained_head_layout"):
        del head._gr_unconstrained_head_layout
    for processor in getattr(runner, "_gr_vocab_slice_processors", ()):
        processor._gr_vocab_slice = None
    setattr(runner, "_gr_vocab_slice_processors", ())


def close_v2_runtime(runner: Any) -> None:
    """Retire a drained graph generation while keeping model-owned projection bindings.

    Startup profiling and the serialized lifecycle caller must stop dispatches
    and consume receipts first. A live borrower is rejected before any runtime
    reference is changed. Decode retirement fences GPU work before stream reuse.
    Weight-only updates keep their existing model-owned cache refresh path.
    """
    from vllm_gr.v1.worker.cuda.head_projection import close_head_slice_workspace
    from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
        uninstall_prefill_graph_manager_v2,
    )

    _require_released_v2_runtime(runner)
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
    from vllm_gr.v1.worker.cuda.stage_capture import _capture_batch_shapes
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2
    from vllm_gr.v1.worker.gr_context import _get_gr_config

    with torch.inference_mode():
        batches = startup_decode_batches(worker)
        if not batches:
            return False
        cfg = _get_gr_config(worker)
        max_width = cfg.beam_max_width
        assert max_width is not None
        extra_widths = tuple(
            w for w in sorted(set(cfg.beam_graph_widths or ()), reverse=True) if w != max_width
        )
        capture_widths = (max_width, *extra_widths)
        total_shapes = len(batches) * len(capture_widths)
        runtime = get_v2_runtime(worker)
        if runtime.startup_max_width is not None:
            owner = getattr(worker, "_gr_gpu_stage_runner", None)
            if owner is None or not owner.closed:
                raise RuntimeError(
                    "Asynchronous scheduling startup encountered an incomplete capture state"
                )
            validate_stage_hooks_type(owner.hooks, CudaStageHooksV2)
            graph = getattr(worker, "_beam_decode_graph", None)
            failed_count = 0
            for width in capture_widths:
                for batch in batches:
                    shape = (batch, width)
                    if shape in runtime.startup_shape_failures or shape in runtime.runtime_failures:
                        failed_count += 1
                    elif graph is None or not graph.select(batch, width).ready:
                        raise RuntimeError("Published Decode graph is not ready")
            return failed_count < total_shapes
        if getattr(worker, "_gr_gpu_stage_runner", None) is not None:
            raise RuntimeError(
                "Asynchronous scheduling startup encountered an incomplete capture state"
            )
        shape_failures = _capture_batch_shapes(
            worker,
            batches,
            capture_widths,
            max_width=max_width,
            hooks_type=CudaStageHooksV2,
            allow_eager_fallback=allow_eager_fallback,
            log_radix_summary=not profile_only,
        )
        runtime.startup_max_width = max_width
        runtime.startup_shape_failures = shape_failures
        runtime.capture_failed = len(shape_failures) == total_shapes
        return not runtime.capture_failed
