# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared CUDA core for asynchronous scheduling and persistent Beam state.

Bindings are views of the existing Worker session registry. Runner-specific
operations are supplied explicitly. Resource rows and physical model rows are explicit
so expanding storage capacity does not implicitly enable concurrent scratch use.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from threading import Condition, Lock
from typing import TYPE_CHECKING, Any, cast

import msgspec
import torch
from torch.cuda.streams import Event as CUDAEvent
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

from vllm_gr.config import resolve_candidate_width
from vllm_gr.config.beam_widths import (
    request_width_schedules,
    scalar_candidate_width,
    stage_candidate_width,
)
from vllm_gr.config.models import (
    ConstraintMode,
    configured_constraint_mode,
    deployment_for,
)
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
from vllm_gr.constraints.versioned_table import (
    VersionedConstraintTable,
    current_backend,
)
from vllm_gr.ops.cuda.gr_stage_ops import (
    prepare_prefill_stage_cuda,
    snapshot_admit_control_cuda,
    write_stage_control_cuda,
)
from vllm_gr.ops.cuda.unconstrained_topk_mcap import (
    FLASH_WIDE_MIN_ROWS,
    LOCAL_TILE_SIZE,
)
from vllm_gr.ops.cuda.unconstrained_topk_mcap import (
    MCarryTopKScratch as UnconstrainedTopKScratch,
)
from vllm_gr.ops.cuda.unconstrained_topk_mcap import (
    allocate_mcap_topk_scratch as allocate_unconstrained_topk_scratch,
)
from vllm_gr.ops.cuda.unconstrained_topk_mcap import (
    repair_emit,
    stream_slice,
)
from vllm_gr.ops.cuda.unconstrained_topk_mcap import (
    unconstrained_topk_mcap_out as unconstrained_topk_out,
)
from vllm_gr.v1.attention.backends.beam_prefix_policy import configured_fa_version
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    SUPPORTED_BEAM_BATCH_SIZES,
    BeamBatchFailure,
    BeamBatchResult,
    BeamOutputOptions,
)
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRDispatchSession,
    GRExecutionCapacity,
    GRRetireMetadata,
    GRRetireResult,
    GRStageKind,
    GRStageMetadata,
    GRWorkerResult,
    validate_dispatch,
    validate_dispatch_session,
)
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.beam.session import BeamSearchSession
from vllm_gr.v1.worker.cuda.beam_final_output import GPUBeamFinalOutput
from vllm_gr.v1.worker.cuda.beam_search_runner import (
    BeamBatchSearchRunner,
    BeamCandidateBatch,
    BeamSearchRunner,
)
from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import BeamPostprocessWorkspaceKey
from vllm_gr.v1.worker.cuda.gpu_stage_hooks import (
    CudaStageHooks,
    CudaStageHooksType,
    validate_stage_hooks_type,
)
from vllm_gr.v1.worker.cuda.gr_inputs import (
    GRInputBuffers,
    PreparedGRInputs,
    bind_device_inputs,
)
from vllm_gr.v1.worker.cuda.head_projection import (
    SLICE_AUTO,
    ProjectionSliceWorkspace,
    SliceOrder,
    head_slice_order,
    head_slice_plan,
    project_slices,
    projection_accepts,
    unconstrained_head_weight,
    worker_slice_workspace,
)
from vllm_gr.v1.worker.outputs import GRModelRunnerOutput
from vllm_gr.v1.worker.sliced_logits_patch import gr_vocab_slice

METADATA_ABI = 1
_UNCONSTRAINED_HEAD_LAYOUT_LOCK = Lock()
CONTROL_CAPACITY = 2
SUPPORTED_BATCH_SIZES = SUPPORTED_BEAM_BATCH_SIZES


def _batch_finished(is_finished: torch.Tensor, error_code: torch.Tensor) -> torch.Tensor:
    """Finish a logical batch only when all members finish or any member errors."""
    return is_finished.all() | (error_code != 0).any()


@dataclass(frozen=True)
class BeamRequestBinding:
    session_id: str
    item_index: int
    native_request_id: str
    state_row: int
    kv_slot: int
    workspace_row: int


@dataclass(frozen=True)
class BeamDispatchEntry:
    binding: BeamRequestBinding
    metadata: GRStageMetadata
    row_offset: int
    row_count: int


@dataclass(frozen=True)
class BeamDispatchExecution:
    entries: tuple[BeamDispatchEntry, ...]
    num_model_rows: int
    metadata_abi: int = METADATA_ABI


# The upstream base is intentionally outside the explicit mypy boundary.
class AsyncGPUBeamOutput(AsyncModelRunnerOutput):  # type: ignore[misc]
    """Only the executor's output consumer waits and constructs the IPC value."""

    def __init__(
        self,
        owner: GPUBeamStageRunner,
        execution: BeamDispatchExecution,
        slot: int,
        terminal_payload: bool,
    ):
        self.owner = owner
        self.execution = execution
        self.slot = slot
        self.terminal_payload = terminal_payload
        self._output: ModelRunnerOutput | None = None
        self._lock = Lock()

    def get_kv_connector_output(self) -> None:
        return None

    def get_output(self) -> ModelRunnerOutput:
        with self._lock:
            if self._output is not None:
                return self._output
            # CUDA/D2H failures are fatal and must reach the native Executor
            # failure channel. Never publish a successful release after one.
            try:
                if self.terminal_payload:
                    controls = [self.owner.final_output.wait_embedded_control()]
                else:
                    self.owner.copy_done[self.slot].synchronize()
                    controls = self.owner.host_control[self.slot].tolist()
                self._output = self._convert(controls, final_ready=self.terminal_payload)
            except (ValueError, TypeError, IndexError) as error:
                self._output = self._conversion_failure(error)
            finally:
                with self.owner.control_drained:
                    self.owner.control_busy[self.slot] = False
                    self.owner.control_drained.notify_all()
            results = getattr(self._output, GR_WORKER_RESULT_ATTR)
            # The Scheduler looks ahead, so a terminal receipt from an earlier
            # stage can still be followed by an already-issued successor. Only
            # the declared last stage proves that nothing is still in transit;
            # early termination keeps the explicit retirement round trip.
            last_stage = self.execution.entries[-1].metadata.is_last_stage
            if last_stage and any(result.finished for result in results.values()):
                self.owner.request_terminal_release()
            if self.owner.release_terminal_if_drained():
                session_id = self.owner.binding.session_id
                result = results[session_id]
                results[session_id] = replace(result, resources_released=True)
            return self._output

    def _conversion_failure(self, error: Exception) -> ModelRunnerOutput:
        results = {}
        for entry in self.execution.entries:
            m = entry.metadata
            failure = BeamBatchResult(
                BEAM_BATCH_PROTOCOL_VERSION,
                m.session_id,
                None,
                BeamBatchFailure("worker_output_error", str(error), entry.binding.item_index),
            )
            terminal = self.owner.final_output.failure(self.owner, failure)
            results[m.session_id] = GRWorkerResult(
                m.session_id,
                m.dispatch_id,
                m.stage_index,
                0,
                m.output_device_state,
                True,
                terminal,
                owner_generation=m.owner_generation,
            )
        req_ids = [binding.native_request_id for binding in self.owner.bindings]
        out = GRModelRunnerOutput(req_ids=req_ids, sampled_token_ids=[[] for _ in req_ids])
        setattr(out, GR_WORKER_RESULT_ATTR, results)
        return out

    def _convert(self, controls: list[list[int]], *, final_ready: bool) -> ModelRunnerOutput:
        if len(controls) != len(self.execution.entries):
            raise ValueError("Asynchronous scheduling control snapshot has the wrong row count")
        req_ids, sampled, results = [], [], {}
        for entry, (produced, finished, error) in zip(self.execution.entries, controls):
            m = entry.metadata
            terminal = None
            final_output = self.owner.final_output
            if error:
                failure = BeamBatchResult(
                    protocol_version=BEAM_BATCH_PROTOCOL_VERSION,
                    batch_id=m.session_id,
                    output=None,
                    failure=BeamBatchFailure(
                        "beam_device_error",
                        f"Beam device error {error}",
                        entry.binding.item_index,
                    ),
                )
                terminal = final_output.failure(self.owner, failure)
            elif finished and not self.owner.cancelled:
                try:
                    terminal = final_output.consume(self.owner, ready=final_ready)
                except (ValueError, TypeError, IndexError) as exc:
                    failure = BeamBatchResult(
                        protocol_version=BEAM_BATCH_PROTOCOL_VERSION,
                        batch_id=m.session_id,
                        output=None,
                        failure=BeamBatchFailure(
                            "beam_final_output_error",
                            f"Failed to materialize final Beam output: {exc}",
                            entry.binding.item_index,
                        ),
                    )
                    terminal = final_output.failure(self.owner, failure)
            # These are scheduler placeholders. They must never be used as
            # model inputs or published as generated Beam sequences.
            results[m.session_id] = GRWorkerResult(
                m.session_id,
                m.dispatch_id,
                m.stage_index,
                produced,
                m.output_device_state,
                bool(finished),
                terminal,
                owner_generation=m.owner_generation,
            )
        req_ids = [binding.native_request_id for binding in self.owner.bindings]
        sampled = [([0] if produced else []) for _ in req_ids]
        out = GRModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
        )
        setattr(out, GR_WORKER_RESULT_ATTR, results)
        return out


def should_replay_decode_graph(
    worker: Any, graph: Any, *, capture_failed: bool | None = None
) -> bool:
    """Resolve decode graph replay, preserving unexpected-missing invariants."""
    from vllm_gr.v1.worker.gr_context import (
        _get_gr_config,
    )

    requested = not worker.model_config.enforce_eager and _get_gr_config(worker).beam_graph_enabled
    if not requested:
        return False
    if capture_failed is None:
        capture_failed = getattr(worker, "_gr_async_decode_graph_capture_failed", False)
    if capture_failed:
        if graph is not None:
            raise RuntimeError("Decode capture failed but a graph is still published")
        return False
    if graph is not None:
        if not graph.ready:
            raise RuntimeError("Published Decode graph is not ready")
        return True
    raise RuntimeError("Asynchronous scheduling graph mode requires successful startup capture")


def _get_unconstrained_head_layout(
    worker: Any,
) -> tuple[torch.Tensor, torch.Event] | None:
    """Cache a read-only, vocabulary-contiguous head for Decode."""
    weight = unconstrained_head_weight(worker)
    if weight is None:
        return None
    head = worker.model.lm_head
    # Weight-only reload preserves shape/dtype. Refresh the head-owned cache in
    # the post-load hooks installed at model load instead of a tensor-version key:
    # existing stage runners retain this storage and must see the new weights.
    with _UNCONSTRAINED_HEAD_LAYOUT_LOCK:
        cached = getattr(head, "_gr_unconstrained_head_layout", None)
        if cached is not None:
            return cast(tuple[Any, Any], cached)
        transposed = weight.detach().T.contiguous()
        # CUDA-specific external events preserve this dependency as a wait
        # node in captured heads; torch.Event does not expose that option.
        ready = CUDAEvent(external=True)
        ready.record(torch.cuda.current_stream(weight.device))
        head._gr_unconstrained_head_layout = (transposed, ready)
        return transposed, ready


class _HeadLogits:
    """LM-head logits buffers, allocated only for the mode in use.

    A stage switch releases the inactive mode, so an ``auto`` session never
    keeps the full-vocabulary buffer alive beside the slice buffer.
    """

    def __init__(
        self,
        layout: tuple[torch.Tensor, torch.Event] | None,
        device: torch.device,
        workspace: ProjectionSliceWorkspace | None = None,
        *,
        wide_logits: torch.Tensor | None = None,
    ) -> None:
        self._layout = layout
        self._wide_logits = wide_logits
        self._device = device
        self._workspace = workspace if workspace is not None else ProjectionSliceWorkspace(device)
        self.full: torch.Tensor | None = None

    @property
    def slice(self) -> torch.Tensor | None:
        return self._workspace.tile

    def can_project_wide(self, rows: int) -> bool:
        shared = self._wide_logits
        return (
            shared is not None
            and self._layout is not None
            and FLASH_WIDE_MIN_ROWS <= rows <= shared.shape[0]
            and shared.shape[1] == self._layout[0].shape[1]
            and shared.dtype == self._layout[0].dtype
            and shared.device == self._device
        )

    def full_buffer(self, rows: int) -> torch.Tensor | None:
        """``[rows, vocab]`` logits for the monolithic path."""

        if self._layout is None or rows <= 0:
            return None
        if self._wide_logits is not None and self.can_project_wide(rows):
            # The exclusive Decode owner consumes the projection on the same
            # stream. Each stats CTA sanitizes only the tile it just loaded.
            # No other reader needs the raw logits after Top-K.
            self.release_full()
            return self._wide_logits[:rows]
        if self.full is None or self.full.shape[0] < rows:
            self.full = torch.empty(
                (rows, self._layout[0].shape[1]),
                dtype=self._layout[0].dtype,
                device=self._device,
            )
        return self.full[:rows]

    def slice_buffer(self, rows: int, cols: int) -> torch.Tensor | None:
        """``[rows, cols]`` logits for one vocabulary block of the sliced path."""

        if self._layout is None or rows <= 0 or cols <= 0:
            return None
        return self._workspace.acquire_tile(rows, cols, self._layout[0].dtype)

    def release_full(self) -> None:
        """Drop the monolithic logits buffer after its last reader."""
        self.full = None

    def release_slice(self) -> None:
        """Drop the slice logits buffer after its last reader."""
        self._workspace.release()


if TYPE_CHECKING:
    from vllm_gr.v1.worker.cuda.streaming_constrained_head import (
        StreamingConstrainedHead,
    )


def _stage_hidden(owner: GPUBeamStageRunner, hidden: torch.Tensor) -> torch.Tensor:
    """Copy Decode hidden states out of the graph's shared replay buffer.

    ``BeamDecodeGraph.replay()`` returns the graph's static output, which the
    next replay of the same geometry overwrites.  Decode keeps working storage
    for its logits, so the sliced path stages hidden states in a private buffer
    instead of aliasing that output across ``execute`` and ``sample``.
    """

    rows, width = hidden.shape
    staged = owner._hidden_staging
    if (
        staged is None
        or staged.shape[0] < rows
        or staged.shape[1] != width
        or staged.dtype != hidden.dtype
        or staged.device != hidden.device
    ):
        staged = torch.empty((rows, width), dtype=hidden.dtype, device=hidden.device)
        owner._hidden_staging = staged
    target = staged[:rows]
    target.copy_(hidden)
    return target


def _hidden_logits(owner: GPUBeamStageRunner, hidden: torch.Tensor) -> torch.Tensor | None:
    """Turn Decode hidden states into logits, or publish them for slicing."""

    if getattr(owner, "backend", None) is not None and owner._streaming_head_for(hidden):
        owner.hidden = _stage_hidden(owner, hidden)
        return None
    if owner._head_slice_request:
        # The row count decides whether slicing pays for this stage.
        cols = owner.head_slice_cols(hidden.shape[0])
        layout = getattr(owner, "_head_layout", None)
        if cols and (layout is None or projection_accepts(hidden, layout[0])):
            # A mixed ``auto`` session must not keep the full-vocabulary buffer
            # alive beside the slice buffer.  The previous stage's ``sample``
            # already consumed it, and no logits buffer is graph-captured.
            owner._head_buffers.release_full()
            # Blocks are reduced before the next one is produced, so only the
            # hidden states travel forward from here.
            owner.hidden = _stage_hidden(owner, hidden)
            owner._active_slice_cols = cols
            return None
    owner._head_buffers.release_slice()
    owner.hidden = None
    return owner._decode_logits(hidden)


def _active_decode_width(owner: Any) -> int:
    """Return the logical Decode input width for the current prepared step."""
    prepared = getattr(owner, "prepared", None)
    view = getattr(prepared, "batch_view", None)
    if view is not None:
        return int(view.input_width)
    inputs = getattr(owner, "inputs", None)
    if inputs is not None:
        return int(inputs.width)
    return int(owner.beam.state.beam_width)


def _has_live_decode_graphs(worker: Any) -> bool:
    """Return whether the worker currently retains any captured Decode graph."""
    graph = getattr(worker, "_beam_decode_graph", None)
    bindings = getattr(graph, "_bindings", None)
    return isinstance(bindings, dict) and bool(bindings)


def _prune_shared_stage_pools(
    worker: Any,
    context: Any,
    view: BeamBatchExecutionView,
) -> tuple[int, ...]:
    """Release uncaptured dynamic stage pools between idle V2 sessions.

    Retains only widths referenced by live captured graph bindings and the
    upcoming session's Decode input widths.
    """
    from vllm_gr.v1.beam.dynamic_width import prune_stage_pools

    keep_widths: set[int] = set()
    graph = getattr(worker, "_beam_decode_graph", None)
    bindings = getattr(graph, "_bindings", None)
    if isinstance(bindings, dict):
        keep_widths.update(int(sig.beam_width) for sig in bindings)
    if view.dynamic_beam_widths is not None:
        keep_widths.update(int(width) for width in view.dynamic_beam_widths[:-1])
    else:
        keep_widths.add(int(view.beam_width))
    return cast(tuple[int, ...], prune_stage_pools(context, keep_widths))


class GPUBeamStageRunner:
    """One exclusive execution owner, using the existing session/state/workspace."""

    def __init__(
        self,
        worker: Any,
        beam: BeamBatchSearchRunner,
        bindings: tuple[BeamRequestBinding, ...],
        backend: CUDAConstraintBackend | VersionedConstraintTable | None,
        hooks: CudaStageHooks,
        trie_ids: tuple[int, ...] | None = None,
    ):
        expected = tuple(range(len(bindings)))
        if not bindings or (
            tuple(binding.item_index for binding in bindings) != expected
            or tuple(binding.kv_slot for binding in bindings) != expected
            or tuple(binding.state_row for binding in bindings) != expected
            or tuple(binding.workspace_row for binding in bindings) != expected
            or tuple(binding.native_request_id for binding in bindings) != beam.layout.request_ids
            or any(binding.session_id != beam.layout.session_id for binding in bindings)
        ):
            raise ValueError("GR binding disagrees with existing session resources")
        context = beam.session.context
        if (
            getattr(context, "_gr_execution_owner", None) is not None
            or beam.workspace.execution_owner is not None
        ):
            raise RuntimeError("Beam context already has an execution owner")
        self.worker, self.beam, self.bindings, self.backend = worker, beam, bindings, backend
        self.binding = bindings[0]
        self.batch_view = beam.layout
        # Device indexing is part of Decode binding and must not upload a CPU
        # index tensor while a CUDA graph is being captured.
        self.state_rows = torch.tensor(
            tuple(binding.state_row for binding in bindings),
            dtype=torch.long,
            device=beam.state.device,
        )
        self.hooks: CudaStageHooks = hooks
        self.previous: GRStageMetadata | None = None
        self.pending: tuple[BeamDispatchExecution, int] | None = None
        # Facts proven once per session by ``get_stage_runner``; every Decode
        # admission of this session re-uses them instead of re-deriving them.
        self._dispatch_session: GRDispatchSession | None = None
        self._validated_dispatch: (
            tuple[Any, tuple[GRStageMetadata, ...], GRDispatchSession] | None
        ) = None
        self.control_lock = Lock()
        self.control_drained = Condition(self.control_lock)
        self.control_busy = [False] * CONTROL_CAPACITY
        # Pad each device slot to 16 bytes so every control row has the
        # same alignment. The host and terminal payload still use three words.
        self.device_control = torch.empty(
            (CONTROL_CAPACITY, 1, 4), device=beam.state.device, dtype=torch.int32
        )[..., :3]
        self.host_control = torch.empty(
            (CONTROL_CAPACITY, 1, 3), pin_memory=True, dtype=torch.int32
        )
        self.produced_ready = [torch.Event() for _ in range(CONTROL_CAPACITY)]
        self.copy_done = [torch.Event() for _ in range(CONTROL_CAPACITY)]
        self.copy_stream = torch.cuda.Stream(device=beam.state.device)
        self.last_work = torch.Event()
        self.closed = False
        self.cancelled = False
        self.terminal_release_requested = False
        self.terminal_cleanup_pending = False
        self.execution_error: Exception | None = None
        self.dynamic: Any = None
        self.unconstrained_topk_scratch: UnconstrainedTopKScratch | None = None
        self.inputs: GRInputBuffers | None = None
        self.prepared: PreparedGRInputs | None = None
        self.final_output: GPUBeamFinalOutput
        self.metadata: Any = None
        self.graph: Any = None
        self.logits: torch.Tensor | None = None
        batch_size = len(bindings)
        rows = batch_size * beam.state.beam_width
        host = getattr(worker, "vllm_config", None)
        self.gr_settings = deployment_for(host)
        self._unit_temperature = True
        self._flash_temperature_ok = True
        self.explicit_fa_version = configured_fa_version(host)
        settings = self.gr_settings
        slice_request = 0
        if backend is None and self.hooks.supports_transposed_head:
            slice_request = (
                SLICE_AUTO if settings.head_slice == "auto" else cast(int, settings.head_slice)
            )
        # The transposed copy is only consumed by the opt-in sliced-head path.
        # Gate before creating it: the worker cache retains this allocation.
        self._head_layout = _get_unconstrained_head_layout(worker) if slice_request else None
        # Opt-in vocabulary slicing: drive the LM head one column block at a time
        # and reduce each block before moving on.  ``auto`` slices only the
        # stages whose row count makes it pay; switching modes releases the
        # inactive logits buffer, so a mixed session keeps at most one of the
        # full and slice allocations at a time.
        self.hidden: torch.Tensor | None = None
        self._hidden_staging: torch.Tensor | None = None
        self._head_buffers = _HeadLogits(
            self._head_layout,
            beam.state.device,
            worker_slice_workspace(worker, beam.state.device),
            wide_logits=(
                beam.workspace.flash_logits
                if slice_request == SLICE_AUTO and settings.topk_select == "flash_wide"
                else None
            ),
        )
        self._head_slice_request = slice_request if self._head_layout is not None else 0
        self._head_slice_min_rows = settings.head_slice_min_rows
        self._head_slice_max_bytes = int(settings.head_slice_max_mb * 2**20)
        self._active_slice_cols = 0
        self.input_ids: torch.Tensor
        self.positions: torch.Tensor
        self.slots: torch.Tensor
        self.execution_mask: torch.Tensor
        self.hooks.initialize_inputs(self, rows)
        self.constraint_steps = beam.state.num_generated_tokens[:batch_size]
        w = beam.workspace
        # Candidate geometry is (rows, K): the row count is the beam width and
        # the column count is the independent candidate width.
        candidate_width = w.key.top_k
        self.prefixes = w.prefix_token_ids[:batch_size].reshape(rows, -1)
        self.temperatures = w.temperatures[:batch_size].reshape(rows)
        self.tokens = w.topk_token_ids[:batch_size].reshape(rows, candidate_width)
        self.scores = w.topk_scores[:batch_size].reshape(rows, candidate_width)
        self.valid = w.topk_valid_mask[:batch_size].reshape(rows, candidate_width)
        self.counts = w.topk_valid_counts[:batch_size].reshape(rows)
        self.trie_ids_by_width: dict[int, torch.Tensor] = {}
        self.configure_trie_ids(trie_ids)
        context._gr_execution_owner = self
        beam.workspace.execution_owner = self

    def _streaming_head_for(self, hidden: torch.Tensor) -> StreamingConstrainedHead | None:
        if (
            not self.gr_settings.head_slice
            or self.backend is None
            or self.dynamic is not None
            or not hidden.is_contiguous()
        ):
            return None
        table = current_backend(self.backend)
        from vllm_gr.v1.worker.cuda.streaming_constrained_head import (
            StreamingConstrainedHead,
        )

        # The plan has no persistent ownership of the current table. Scratch
        # is borrowed only in sample(), outside the native Forward graph.
        head = StreamingConstrainedHead.for_worker(
            self.worker, table, hidden.shape[0], self.beam.workspace.key.top_k
        )
        return head if head is not None and head.supports(hidden) else None

    def configure_trie_ids(self, trie_ids: tuple[int, ...] | None) -> None:
        """Keep per-width request-major selectors stable across adapter reuse."""
        if (
            self.backend is None
            or current_backend(self.backend).info.table_metadata.trie_count == 1
        ):
            return
        if trie_ids is None or len(trie_ids) != len(self.bindings):
            raise ValueError("multi-trie execution requires one trie_id per request")
        source = torch.tensor(trie_ids, dtype=torch.int32, device=self.beam.state.device)
        widths = {1, self.beam.state.beam_width, *(self.beam.layout.dynamic_beam_widths or ())}
        for width in widths:
            target = self.trie_ids_by_width.get(width)
            if target is None:
                target = torch.empty(
                    (len(trie_ids) * width,), dtype=torch.int32, device=source.device
                )
                self.trie_ids_by_width[width] = target
            target.view(len(trie_ids), width).copy_(source[:, None])

    def admit(
        self, scheduler_output: Any, *, _defer_prefill_control: bool = False
    ) -> BeamDispatchExecution:
        if self.closed:
            raise RuntimeError("GR session is closed")
        if (
            self.backend is not None
            and not current_backend(self.backend).is_ready
            or self.beam.workspace.execution_owner is not self
            or self.beam.session.context._gr_execution_owner is not self
        ):
            raise RuntimeError("GR backend or shared execution ownership changed")
        if self.pending is not None:
            raise RuntimeError("sample_tokens must consume the previous GR execute state")
        validated = self._validated_dispatch
        self._validated_dispatch = None
        if validated is not None and validated[0] is scheduler_output:
            stages, self._dispatch_session = validated[1], validated[2]
        else:
            stages = validate_dispatch(
                scheduler_output,
                previous=self.previous,
                bindings=self.bindings,
                session=self._dispatch_session if self.previous is not None else None,
            )
        for m in stages:
            state, params = self.beam.state, m.beam_params
            if (
                state.beam_width != params.beam_width
                or state.max_new_tokens != params.max_tokens
                or state.stop_token_ids_config != params.stop_token_ids
                or state.ignore_stop_tokens_config != params.ignore_stop_tokens
            ):
                raise ValueError("GR metadata configuration does not match persistent Beam state")
        if not hasattr(self, "final_output"):
            first = stages[0]
            self.final_output = GPUBeamFinalOutput(
                self, self.bindings, first.beam_params, first.output_options
            )
        elif self.previous is None or self.final_output.bindings != self.bindings:
            first = stages[0]
            if self.final_output.is_compatible(self):
                self.final_output.reset(
                    self, self.bindings, first.beam_params, first.output_options
                )
            else:
                self.final_output = GPUBeamFinalOutput(
                    self, self.bindings, first.beam_params, first.output_options
                )
        entries, offset = [], 0
        for m in stages:
            view = BeamBatchExecutionView.from_stage_metadata(m)
            count = view.num_execution_rows if m.kind is GRStageKind.DECODE else view.batch_size
            entries.append(BeamDispatchEntry(self.binding, m, offset, count))
            offset += count
        with self.control_lock:
            slot = next((i for i, busy in enumerate(self.control_busy) if not busy), None)
            if slot is None:
                raise RuntimeError("both GR dispatch control slots await output consumption")
            self.control_busy[slot] = True
        execution = BeamDispatchExecution(tuple(entries), offset)
        self.pending = execution, slot
        self.previous = stages[0]
        if (
            torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()
        ) or not self.last_work.query():
            torch.cuda.current_stream(self.beam.state.device).wait_event(self.last_work)
        defer_control = (
            _defer_prefill_control
            and len(entries) == 1
            and entries[0].metadata.kind is GRStageKind.PREFILL
        )
        if not defer_control:
            batch_size = len(self.bindings)
            if not snapshot_admit_control_cuda(
                self.beam.state.num_generated_tokens,
                self.device_control[slot, 0],
                batch_size,
            ):
                self.device_control[slot, 0, :1].copy_(
                    self.beam.state.num_generated_tokens[:batch_size].amax().reshape(1)
                )
        return execution

    def prepare_cpu(self, m: GRStageMetadata, slot: int) -> PreparedGRInputs:
        worker = self.worker
        groups = worker.kv_cache_config.kv_cache_groups
        if len(groups) != 1:
            raise RuntimeError("Asynchronous scheduling requires one uniform KV cache group")
        if self.dynamic is not None:
            self.hooks.activate_dynamic_width(
                self,
                BeamBatchExecutionView.from_stage_metadata(m).input_width,
                groups[0].block_size,
            )
        if self.inputs is None:
            self.inputs = GRInputBuffers(
                self.beam.state.beam_width,
                worker.model_config.max_model_len,
                groups[0].block_size,
                self.beam.state.device,
                max_batch=len(self.bindings),
            )
        block_ids = (
            tuple([list(row)] for row in m.kv_blocks)
            if m.kv_blocks is not None
            else tuple(
                self.hooks.decode_block_ids(binding.native_request_id) for binding in self.bindings
            )
        )
        return self.inputs.prepare_cpu_batch(
            m, self.bindings, block_ids_by_request=block_ids, slot=slot
        )

    def _bind_attention(self, m: GRStageMetadata) -> None:
        from vllm_gr.v1.attention.backends.beam_attn_gpu import (
            GPUBeamAttentionBatch,
        )
        from vllm_gr.v1.attention.backends.cuda.metadata import build_async

        if self.prepared is None or self.prepared.metadata != m or self.inputs is None:
            raise RuntimeError(
                "Asynchronous scheduling attention requires this dispatch's CPU preparation"
            )
        worker = self.worker
        views = self.inputs.upload(self.prepared)
        self.device_positions = views["positions"]
        self.metadata = build_async(
            prefix_policy=self.gr_settings.prefix_policy,
            prefix_min_chain_us=self.gr_settings.prefix_min_chain_us,
            explicit_fa_version=self.explicit_fa_version,
            prefix_calibrations=getattr(self.worker, "_gr_prefix_calibrations", None),
            layout=self.prepared.layout,
            views=views,
            session=GPUBeamAttentionBatch(
                self.beam.sessions,
                width=BeamBatchExecutionView.from_stage_metadata(m).input_width,
            ),
            mask=self.execution_mask,
            slots=self.slots,
            block_size=self.inputs.block_size,
            max_model_len=self.inputs.max_model_len,
            num_heads=worker.model_config.get_num_attention_heads(worker.parallel_config),
            num_kv_heads=worker.model_config.get_num_kv_heads(worker.parallel_config),
        )
        names = tuple(
            name for group in worker.kv_cache_config.kv_cache_groups for name in group.layer_names
        )
        self.attention = dict.fromkeys(names, self.metadata)
        self.slot_mappings = dict.fromkeys(names, self.slots)

    def prepare_decode(self, entry: BeamDispatchEntry) -> None:
        # Device binding has no dependency on Host output consumption.
        prepared = self.prepared
        if prepared is None:
            raise RuntimeError(
                "Asynchronous scheduling device binding does not match the prepared dispatch"
            )
        prepared_bindings = (
            prepared.binding if isinstance(prepared.binding, tuple) else (prepared.binding,)
        )
        if prepared.metadata != entry.metadata or prepared_bindings != self.bindings:
            raise RuntimeError(
                "Asynchronous scheduling device binding does not match the prepared dispatch"
            )
        bind_device_inputs(prepared, self)

    def capture_forward(self) -> Any:
        """Return a captured candidate; startup publishes it after cleanup."""
        width = _active_decode_width(self)
        graph = self.hooks.decode_graph(len(self.bindings), width)
        bucket = getattr(getattr(self, "metadata", None), "prefix_length_bucket", 0)
        if bucket:
            graph.select(len(self.bindings), width, bucket)
        graph.capture(self._forward_hidden, persistent_install=self.hooks.persistent_graph_install)
        return graph

    def _forward(self) -> torch.Tensor | None:
        """Eager Decode entry point; publishes hidden when the head is sliced."""

        return _hidden_logits(self, self._forward_hidden(False))

    def head_slice_cols(self, rows: int, *, flash_temperature_ok: bool | None = None) -> int:
        """Vocabulary block width for one selection; 0 means "do not slice"."""

        layout = self._head_layout
        if layout is None:
            return 0
        if flash_temperature_ok is None:
            flash_temperature_ok = self._flash_temperature_ok
        if flash_temperature_ok and self._head_buffers.can_project_wide(rows):
            return 0
        use_slicing, cols = head_slice_plan(
            rows,
            int(layout[0].shape[1]),
            layout[0].element_size(),
            self._head_slice_request,
            self._head_slice_min_rows,
            self._head_slice_max_bytes,
        )
        return int(cols) if use_slicing else 0

    def _decode_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self._try_transposed_head_logits(hidden)
        if logits is not None:
            return logits
        with gr_vocab_slice():
            return self.worker.model.compute_logits(hidden)

    def _select_from_hidden_slices(
        self,
        hidden: torch.Tensor,
        rows: int,
        top_k: int,
        scratch: UnconstrainedTopKScratch,
        candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        counts: torch.Tensor,
        *,
        decode_step: int | None = None,
        observe_order: bool = True,
        warm_flash_fallback: bool = False,
        flash_enabled: bool | None = None,
    ) -> None:
        """Reduce the LM head one vocabulary block at a time.

        Each block is consumed while it is still in cache, so the full
        ``[rows, vocab]`` logits matrix never exists. Each block's retained set
        is merged and repaired on the GPU before the buffer is reused, so no
        host synchronization or repeated head GEMM is needed for exact Top-K.
        """

        if hidden.ndim != 2 or hidden.shape[0] != rows or not hidden.is_contiguous():
            raise RuntimeError(
                "vocabulary slicing expects contiguous hidden states with "
                f"{rows} rows, got shape {tuple(hidden.shape)}"
            )
        layout = self._head_layout
        if layout is None:
            raise RuntimeError("vocabulary slicing requires the transposed head layout")
        transposed, ready = layout
        torch.cuda.current_stream(transposed.device).wait_event(ready)
        cols = self._active_slice_cols
        buffer = self._head_buffers.slice_buffer(rows, cols)
        if buffer is None:
            raise RuntimeError("vocabulary slicing requires a slice logits buffer")
        temperatures = self.temperatures[:rows]

        plan = None
        if decode_step is not None and scratch.select == "flash_sliced":
            if observe_order:
                plan = head_slice_order(
                    self.worker.model.lm_head,
                    decode_step,
                    rows,
                    top_k,
                    transposed.shape[1],
                    cols,
                )
            else:
                # Warmup reads any persisted slice hint without recording dummy
                # tokens in the serving calibration state on the model's real head.
                key = (decode_step, rows, top_k, transposed.shape[1], cols)
                worker = getattr(self, "worker", None)
                head = getattr(getattr(worker, "model", None), "lm_head", None)
                cache = getattr(head, "_gr_slice_cache", None) if head is not None else None
                plan = SliceOrder(key, cache)
        order = plan.order() if plan is not None else None
        allow_flash = plan is not None and (
            self._flash_temperature_ok if flash_enabled is None else flash_enabled
        )
        slices = project_slices(hidden, transposed, buffer, order=order)
        for index, (start, logits) in enumerate(slices):
            first = index == 0
            tile_offset = start // LOCAL_TILE_SIZE
            if first and warm_flash_fallback and allow_flash:
                # A successful Flash selection returns before the first
                # streaming kernel. A request whose temperature disables Flash
                # still needs that FIRST=True specialization, so exercise it
                # before the Flash-enabled call consumes the tile.
                stream_slice(
                    logits,
                    temperatures,
                    top_k,
                    scratch,
                    rows,
                    tile_offset=tile_offset,
                    first=True,
                    allow_inplace_flash=False,
                )
            stream_slice(
                logits,
                temperatures,
                top_k,
                scratch,
                rows,
                tile_offset=tile_offset,
                first=first,
                allow_inplace_flash=allow_flash,
            )
        repair_emit(rows, top_k, scratch, *candidates, counts)
        if plan is not None and order is None and observe_order:
            plan.observe(candidates[0], candidates[2])

    def _try_transposed_head_logits(self, hidden: torch.Tensor) -> torch.Tensor | None:
        layout = self._head_layout
        if (
            not self._head_slice_request
            or layout is None
            or not projection_accepts(hidden, layout[0])
        ):
            # The transposed GEMM belongs to the sliced path; the monolithic
            # head keeps the model's own ``compute_logits``.
            return None
        logits = self._head_buffers.full_buffer(hidden.shape[0])
        if logits is None or hidden.device != logits.device or hidden.dtype != logits.dtype:
            return None
        transposed, ready = layout
        torch.cuda.current_stream(hidden.device).wait_event(ready)
        torch.mm(hidden, transposed, out=logits)
        return logits

    def _forward_hidden(self, capture: bool) -> torch.Tensor:
        return self.hooks.forward_hidden(
            self.input_ids, self.positions, self.attention, self.slot_mappings, capture
        )

    def execute(
        self, scheduler_output: Any, original: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        previous_kind = self.previous.kind if self.previous is not None else None
        execution = self.admit(scheduler_output, _defer_prefill_control=True)
        deferred_prefill_control = (
            len(execution.entries) == 1
            and execution.entries[0].metadata.kind is GRStageKind.PREFILL
        )
        self._unit_temperature = all(
            entry.metadata.beam_params.temperature in (0, 1) for entry in execution.entries
        )
        # Scaling up preserves the ordering of distinct low-precision
        # inputs. Leave downscaling and its possible underflow on i64.
        self._flash_temperature_ok = self._unit_temperature or all(
            0 <= entry.metadata.beam_params.temperature <= 1 for entry in execution.entries
        )
        worker = self.worker
        worker._current_scheduler_output = scheduler_output
        worker._current_beam_data = {}
        worker._current_beam_info = None
        for entry in execution.entries:
            m = entry.metadata
            if m.kind is GRStageKind.PREFILL:
                assert self.pending is not None
                slot = self.pending[1]
                batch_size = len(self.bindings)
                if not (
                    deferred_prefill_control
                    and prepare_prefill_stage_cuda(
                        num_generated=self.beam.state.num_generated_tokens,
                        control=self.device_control[slot, 0],
                        temperatures=self.temperatures,
                        prefixes=self.prefixes,
                        batch_size=batch_size,
                        temperature=float(m.beam_params.temperature),
                    )
                ):
                    if deferred_prefill_control:
                        self.device_control[slot, 0, :1].copy_(
                            self.beam.state.num_generated_tokens[:batch_size].amax().reshape(1)
                        )
                    self.temperatures.fill_(m.beam_params.temperature)
                    self.prefixes.fill_(-1)
                self.hidden = None
                self.logits = self.hooks.prefill_logits(original, scheduler_output, *args, **kwargs)
            else:
                # Pure CPU work can run before the native Prefill staging fence.
                assert self.pending is not None
                self.prepared = self.prepare_cpu(m, self.pending[1])
                if previous_kind is GRStageKind.PREFILL:
                    # Native Prefill may asynchronously read reused CPU input
                    # buffers that the native state update mutates.  The
                    # runner-specific fence orders those Host writes.
                    self.hooks.prefill_stage_fence()
                # Decode does not upload these native input buffers again, so
                # subsequent Decode dispatches need no Host input-prep wait.
                self.hooks.consume_native_state(scheduler_output)
                self._bind_attention(m)
                self.prepare_decode(entry)
                self.logits = self.hooks.decode_logits(self)
        return None

    def sample(self, grammar_output: Any = None) -> AsyncGPUBeamOutput:
        if self.execution_error is not None:
            raise RuntimeError(
                "Asynchronous scheduling execute_model failed"
            ) from self.execution_error
        if grammar_output is not None or self.pending is None:
            raise RuntimeError("GR sample requires a pending dispatch and no grammar output")
        execution, slot = self.pending
        terminal_payload = False
        for entry in execution.entries:
            m = entry.metadata
            if m.produces_output and not self.cancelled:
                model_output = self.hidden if self.hidden is not None else self.logits
                if model_output is None:
                    raise RuntimeError("GR output stage has no native model logits")
                layout = BeamBatchExecutionView.from_stage_metadata(m)
                rows = layout.batch_size if m.kind is GRStageKind.PREFILL else entry.row_count
                candidate_width = layout.candidate_top_k
                device = model_output.device
                candidates = (
                    self.dynamic.candidate_buffers(rows, candidate_width)
                    if self.dynamic is not None
                    else (self.tokens[:rows], self.scores[:rows], self.valid[:rows])
                )
                # The backend's unchecked entry point validates nothing: it
                # addresses outputs as ``row * K + offset`` and skips shape
                # checks.  A candidate buffer whose column count disagrees with
                # the requested K would write past its allocation (K < rows of
                # the view) or leave candidate columns unwritten (K larger).
                # Check the geometry here, before the launch.
                expected = (rows, candidate_width)
                for name, tensor, dtype in (
                    ("candidate token ids", candidates[0], torch.int32),
                    ("candidate logprobs", candidates[1], torch.float32),
                    ("candidate valid mask", candidates[2], torch.bool),
                ):
                    if (
                        tuple(tensor.shape) != expected
                        or tensor.dtype != dtype
                        or tensor.device != device
                        or not tensor.is_contiguous()
                    ):
                        raise RuntimeError(
                            f"GR candidate {name} must be contiguous {dtype} "
                            f"{expected} on {device}, got "
                            f"{tuple(tensor.shape)} {tensor.dtype} {tensor.device}"
                        )
                if self.backend is not None:
                    hidden = self.hidden
                    # Recheck at the lookup boundary so a publication between
                    # Forward and sampling cannot reuse an old table workspace.
                    head = self._streaming_head_for(hidden) if hidden is not None else None
                    trie_ids = self.trie_ids_by_width.get(layout.input_width)
                    if head is not None:
                        assert hidden is not None
                        head.select(
                            hidden,
                            self.prefixes[:rows],
                            self.temperatures[:rows],
                            candidates,
                            self.counts[:rows],
                            self.constraint_steps,
                            trie_ids=trie_ids,
                        )
                    else:
                        if m.kind is not GRStageKind.PREFILL:
                            self._head_buffers.release_slice()
                        logits = self._decode_logits(hidden) if hidden is not None else self.logits
                        current_backend(self.backend).select_out_unchecked(
                            logits,
                            ConstraintMetadata(
                                self.prefixes[:rows],
                                self.temperatures[:rows],
                                0,
                                layout.candidate_top_k,
                                trie_ids=trie_ids,
                            ),
                            out_token_ids=candidates[0],
                            out_logprobs=candidates[1],
                            out_valid_mask=candidates[2],
                            out_valid_counts=self.counts[:rows],
                            device_step=self.constraint_steps,
                            specialize_steps=self.hooks.specialize_constraint_steps,
                        )
                else:
                    sliced = self.hidden is not None
                    logits = None if sliced else model_output[:rows]
                    if sliced:
                        assert self._head_layout is not None
                        vocab_size = int(self._head_layout[0].shape[1])
                    else:
                        vocab_size = int(model_output.shape[-1])
                    scratch = self._unconstrained_scratch(
                        layout.candidate_top_k, vocab_size, device
                    )
                    if sliced:
                        self._select_from_hidden_slices(
                            self.hidden,
                            rows,
                            layout.candidate_top_k,
                            scratch,
                            candidates,
                            self.counts[:rows],
                            decode_step=m.decode_step,
                        )
                    else:
                        unconstrained_topk_out(
                            logits,
                            self.temperatures[:rows],
                            layout.candidate_top_k,
                            scratch,
                            candidates[0],
                            candidates[1],
                            candidates[2],
                            self.counts[:rows],
                            unit_temperature=self._unit_temperature,
                            allow_scaled_flash=self._flash_temperature_ok,
                        )
                candidate_batch = BeamCandidateBatch(layout, *candidates)
                if self.dynamic is not None:
                    self.dynamic.advance(layout, candidates, m.is_last_stage)
                elif m.kind is GRStageKind.PREFILL:
                    self.beam.initialize_from_prefill(candidate_batch)
                else:
                    self.beam.advance(candidate_batch)
            batch_size = len(self.bindings)
            control = self.device_control[slot, 0]
            if not write_stage_control_cuda(
                self.beam.state.num_generated_tokens,
                self.beam.state.is_finished,
                self.beam.state.error_code,
                control,
                batch_size,
            ):
                state_rows = slice(0, batch_size)
                control[:1].copy_(
                    self.beam.state.num_generated_tokens[state_rows].amax().reshape(1) - control[:1]
                )
                control[1:2].copy_(
                    _batch_finished(
                        self.beam.state.is_finished[state_rows],
                        self.beam.state.error_code[state_rows],
                    ).reshape(1)
                )
                control[2:3].copy_(self.beam.state.error_code[state_rows].amax().reshape(1))
            # The fixed-length terminal stage returns one packed payload whose
            # header replaces the separate per-stage control D2H.
            if m.is_last_stage:
                terminal_payload = self.final_output.enqueue(self, control)
        stream = torch.cuda.current_stream(self.beam.state.device)
        self.produced_ready[slot].record(stream)
        self.last_work.record(stream)
        if not terminal_payload:
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.produced_ready[slot])
                self.host_control[slot].copy_(self.device_control[slot], non_blocking=True)
                self.copy_done[slot].record(self.copy_stream)
        self.hooks.finish_native_output()
        # The dispatch consumed its native projection; drop the reference so
        # the next Decode does not hold two [rows, vocab] matrices at once.
        self.logits = None
        self.pending = None
        return AsyncGPUBeamOutput(self, execution, slot, terminal_payload)

    def completion_view(self, binding: BeamRequestBinding) -> dict[str, torch.Tensor]:
        if self.closed or binding not in self.bindings:
            raise RuntimeError("completion view requires a live matching binding")
        if self.pending is not None:
            raise RuntimeError("completion view requires the current dispatch to be sampled")
        torch.cuda.current_stream(self.beam.state.device).wait_event(self.last_work)
        return {
            name: value[binding.state_row : binding.state_row + 1]
            for name, value in vars(self.beam.state).items()
            if isinstance(value, torch.Tensor)
        }

    def request_release(self, metadata: GRRetireMetadata) -> AsyncGRRetireOutput:
        if (
            self.previous is None
            or metadata.session_id != self.binding.session_id
            or metadata.owner_generation != self.previous.owner_generation
            or self.pending is not None
        ):
            raise RuntimeError(
                "Asynchronous scheduling retirement identity does not match the drained execution"
            )
        self.final_output.abort(self)
        self.cancel(self.binding)
        return AsyncGRRetireOutput(self, metadata)

    def request_terminal_release(self) -> None:
        """Stop further work after a terminal receipt; release after all consumers drain."""
        with self.control_lock:
            if self.terminal_release_requested:
                return
            # A terminal control snapshot already proves that device execution
            # stopped. Avoid enqueueing the fallback cancel writes on the hot
            # path; any look-ahead receipt is covered by the latest last_work.
            self.final_output.abort(self)
            self.cancelled = True
            self.terminal_release_requested = True

    def release_terminal_if_drained(self) -> bool:
        """Release on the last terminal output consumer, without a control dispatch."""
        with self.control_lock:
            ready = (
                self.terminal_release_requested
                and not self.terminal_cleanup_pending
                and not self.closed
                and self.pending is None
                and not any(self.control_busy)
            )
            if ready:
                if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("GR release cannot run during CUDA graph capture")
                self.terminal_cleanup_pending = True
        if not ready:
            return False
        self.release(
            self.binding,
            consumer_done=self.final_output.consumer_done(self),
        )
        # Native Scheduler cleanup normally arrives in the next
        # SchedulerOutput.finished_req_ids. The fused terminal path has no
        # follow-up control dispatch, so retire the Worker's cached request
        # locally after all GPU and output consumers have drained.
        cleanup = SchedulerOutput.make_empty()
        cleanup.finished_req_ids.update(binding.native_request_id for binding in self.bindings)
        self.hooks.consume_native_state(cleanup)
        # release() closes the GPU owner before this native bookkeeping.
        # Publish the consumer's completion only after native cleanup succeeds.
        with self.control_lock:
            self.terminal_cleanup_pending = False
        return True

    @torch.inference_mode()  # type: ignore[misc]
    def cancel(self, binding: BeamRequestBinding) -> None:
        if binding not in self.bindings:
            raise ValueError("cancel binding mismatch")
        if self.closed or self.cancelled:
            return
        if self.pending is not None:
            raise RuntimeError("sample the dispatched work before cancellation")
        stream = torch.cuda.current_stream(self.beam.state.device)
        stream.wait_event(self.last_work)
        rows = slice(0, len(self.bindings))
        self.beam.state.is_finished[rows].fill_(True)
        self.beam.state.active_mask[rows].zero_()
        self.last_work.record(stream)
        self.cancelled = True

    def release(self, binding: BeamRequestBinding, *, consumer_done: torch.Event) -> None:
        if binding not in self.bindings:
            raise ValueError("release binding mismatch")
        if self.closed:
            return
        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("GR release cannot run during CUDA graph capture")
        with self.control_lock:
            if self.pending is not None or any(self.control_busy):
                raise RuntimeError("GR release requires dispatch and output-consumer drain")
        if not self.last_work.query():
            torch.cuda.current_stream(self.beam.state.device).wait_event(self.last_work)
        self.beam.end_session(consumer_done=consumer_done)
        # Cached adapters are drained and reused across sessions; drop the
        # monolithic logits buffer so adapters for other batch sizes do not
        # retain their own [rows, vocab] allocation between requests.
        self._head_buffers.release_full()
        # Keep fixed-address graph storage for compatible, fully drained reuse.
        self.closed = True
        self.beam.session.context._gr_execution_owner = None
        self.beam.workspace.execution_owner = None
        for member in self.bindings:
            self.worker._beam_sessions.pop(member.native_request_id, None)

    def warmup_postprocess(self) -> None:
        """Compile persistent Beam postprocess kernels before the first request."""
        previous = self.previous
        if previous is None:
            raise RuntimeError("Beam postprocess warmup requires stage metadata")
        self._warmup_stage_boundaries(previous)
        self._warmup_candidates(previous)
        self._warmup_shorter_budgets(previous)
        # Populate the reserved candidate workspace once; every Prefill and
        # Decode launch consumes one of its row slices instead of allocating
        # transient candidate tensors, whose pointer offsets still match serving.
        candidates = self._warmup_workspace_candidates()
        prefill_candidates = tuple(
            (
                candidates[0][index : index + 1],
                candidates[1][index : index + 1],
                candidates[2][index : index + 1],
            )
            for index in range(len(self.beam.runners))
        )
        width = int(self.beam.state.beam_width)
        decode_candidates = tuple(
            (
                candidates[0][index * width : (index + 1) * width],
                candidates[1][index * width : (index + 1) * width],
                candidates[2][index * width : (index + 1) * width],
            )
            for index in range(len(self.beam.runners))
        )
        # Run Prefill first so the rows are initialized before Decode input
        # binding validates them. An uninitialized row sets ERROR_DISPATCH_STATE,
        # which disables every advance and leaves no completed beam to pack.
        for runner, runner_candidates in zip(self.beam.runners, prefill_candidates):
            runner._warmup_prefill(runner_candidates)
        # Bind each Decode step only after every batch row has advanced through
        # its predecessor. Serving binds at the same transition, and Triton
        # specializes integer arguments and WIDTH_BLOCK, so warm every configured
        # input width for every Decode step.
        decode_steps = max(self.beam.state.max_new_tokens - 1, 0)
        bind_widths = self._warmup_decode_bind_widths()
        for step in range(decode_steps):
            for bind_width in bind_widths:
                self._warmup_decode_bind(step, bind_width)
            # Advance each runner through its Decode steps without resetting,
            # so the completed beams are still present when final packing warms
            # its kernels.
            for runner, runner_candidates in zip(self.beam.runners, decode_candidates):
                runner._warmup_decode_step(step, runner_candidates)
        output = self._warmup_final_output(previous)
        output.warmup(self)
        if getattr(getattr(output, "layout", None), "fixed_columns", False) is True:
            # gRPC requests may include parent indices, which disables fixed
            # columns and launches the length-penalty ranking kernel. Warm that
            # general layout too; drop the fixed buffer first so the profile
            # peak is the larger selection scratch, not two payloads at once.
            del output
            alternate = self._warmup_final_output(previous, include_parent_beam_indices=True)
            alternate.warmup(self)
            del alternate
        else:
            del output
        # A zero length penalty skips the ranking kernel and hands the raw
        # completed-score rows to the unmasked Top-K. When the capacity is not
        # a multiple of four, later rows are not 16-byte aligned and compile
        # their own Top-K variant; warm that alignment through the general
        # layout while holding a single payload.
        completed_capacity = getattr(self.beam.state, "completed_capacity", None)
        if (
            completed_capacity is not None
            and len(self.bindings) > 1
            and int(completed_capacity) % 4 != 0
        ):
            zero_penalty = self._warmup_final_output(
                previous, include_parent_beam_indices=True, length_penalty=0.0
            )
            zero_penalty.warmup(self)
            del zero_penalty
        # Restore the reset state only after final packing has read the beams.
        self.beam.warmup_reset()

    def _warmup_shorter_budgets(self, previous: GRStageMetadata, *, launch: bool = True) -> None:
        """Warm shorter serving budgets (CAPACITY and STEPS specializations).

        Only budgets below the capture budget are covered: the dummy state is
        intentionally capped at ``_WARMUP_DECODE_STEPS`` so startup memory stays
        bounded. A first request whose ``max_new_tokens`` exceeds that budget
        still compiles its own CAPACITY/STEPS/MAX_TOKENS specializations.
        """
        if self.backend is not None:
            # Constraint tables require exactly CONSTRAINT_TABLE_MAX_DECODE_STEPS
            # tokens, so the shorter serving budgets are unreachable.
            return
        state = self.beam.state
        if not hasattr(state, "completed_capacity") or state.device.type != "cuda":
            return
        max_tokens = int(state.max_new_tokens)
        if max_tokens <= 1:
            return
        width = int(state.beam_width)
        candidate_width = int(state.candidate_width)
        result_width = int(self._warmup_result_width())
        length_penalty = float(previous.beam_params.length_penalty)
        for short_tokens in range(1, max_tokens):
            capacity = candidate_width + (short_tokens - 1) * width * candidate_width
            if launch:
                self._warmup_short_validate(short_tokens, capacity)
            self._warmup_short_output(
                short_tokens, capacity, result_width, length_penalty, launch=launch
            )
            if launch:
                self._warmup_short_reset(short_tokens, capacity)

    def _warmup_short_validate(self, short_tokens: int, capacity: int) -> None:
        from vllm.triton_utils import triton

        from vllm_gr.ops.cuda import beam_state as beam_state_ops

        state = self.beam.state
        width = int(state.beam_width)
        block = triton.next_power_of_2(width)
        # The warmup geometry describes ``short_tokens``, so feed the kernel a
        # matching max-token scalar instead of the capture budget held by the
        # real state. It is a runtime scalar (not specialized), but keeping the
        # inputs consistent avoids a latent trap if anyone asserts warmup output.
        batch_size = len(self.beam.runners)
        short_limits = torch.full(
            (batch_size,), short_tokens, dtype=torch.int32, device=state.device
        )
        for runner in self.beam.runners:
            short_max = short_limits[runner.state_index : runner.state_index + 1]
            s, w = runner._state, runner._scratch
            calls = [(1, True, False)]
            if short_tokens >= 2:
                calls.append((width, False, True))
            if short_tokens >= 3:
                calls.append((width, False, False))
            for rows, prefill, final_decode in calls:
                beam_state_ops._validate_step_kernel[(1,)](
                    s["is_initialized"],
                    s["is_finished"],
                    s["error_code"],
                    s["num_generated_tokens"],
                    s["num_decode_steps"],
                    short_max,
                    s["num_completed"],
                    w["row_counts"],
                    w["row_errors"],
                    w["row_valid_counts"],
                    w["row_offsets"],
                    w["execute"],
                    w["reorder"],
                    w["next_completed"],
                    ROWS=rows,
                    BLOCK=block,
                    CAPACITY=capacity,
                    KV_CAPACITY=runner._kv_capacity,
                    PREFILL=prefill,
                    FINAL_DECODE=final_decode,
                )

    def _warmup_short_output(
        self,
        short_tokens: int,
        capacity: int,
        result_width: int,
        length_penalty: float,
        *,
        launch: bool = True,
    ) -> None:
        from vllm.triton_utils import triton

        from vllm_gr.ops.cuda import beam_state as beam_state_ops
        from vllm_gr.ops.cuda.beam_selection import (
            _hierarchical_topk_out,
            allocate_beam_selection_scratch,
        )
        from vllm_gr.v1.worker.cuda.beam_final_output import (
            _CONTROL_WORDS,
            _PayloadLayout,
        )

        state = self.beam.state
        width = int(state.beam_width)
        candidate_width = int(state.candidate_width)
        batch_size = len(self.bindings)
        device = state.device
        selected = self.tokens.view(-1)[:result_width]
        # A short request allocates its history and completed arrays with the
        # short strides; warming from the capture's longer buffers would leave
        # the second request's pointer-alignment specialization cold. Use
        # short-stride buffers to mirror serving.
        history_tokens = torch.empty(
            (batch_size, short_tokens, width), dtype=torch.int32, device=device
        )
        history_parents = torch.empty(
            (batch_size, short_tokens, width), dtype=torch.int32, device=device
        )
        completed_tokens = torch.empty((batch_size, capacity), dtype=torch.int32, device=device)
        completed_scores = torch.empty((batch_size, capacity), dtype=torch.float32, device=device)
        completed_parents = torch.empty((batch_size, capacity), dtype=torch.int32, device=device)
        completed_lengths = torch.empty((batch_size, capacity), dtype=torch.int32, device=device)
        completed_reasons = torch.empty((batch_size, capacity), dtype=torch.int32, device=device)
        for fixed in (True, False):
            # Warm the terminal hierarchical Top-K for the shorter budget too:
            # its capacity differs between the fixed and general layouts, so a
            # one-token request otherwise compiles a new local Top-K variant.
            selection_capacity = min(capacity, width * candidate_width) if fixed else capacity
            selection_scratch = allocate_beam_selection_scratch(
                1, 1, selection_capacity, result_width, device
            )
            zero_score = torch.zeros((1, 1), dtype=torch.float32, device=device)
            selection_scores = torch.zeros(
                (1, selection_capacity), dtype=torch.float32, device=device
            )
            if launch:
                _hierarchical_topk_out(
                    zero_score,
                    selection_scores,
                    None,
                    1,
                    1,
                    selection_capacity,
                    result_width,
                    selection_scratch,
                )
                # The fixed layout and a zero length penalty pass the raw
                # completed-score rows to the unmasked Top-K. Short budgets
                # allocate those rows with the short stride, so a row whose
                # pointer is not 16-byte aligned needs its own variant.
                for request_index in range(batch_size):
                    row_scores = completed_scores[request_index : request_index + 1]
                    if row_scores.data_ptr() % 16 == selection_scores.data_ptr() % 16:
                        continue
                    row_scores.zero_()
                    _hierarchical_topk_out(
                        zero_score,
                        row_scores,
                        None,
                        1,
                        1,
                        selection_capacity,
                        result_width,
                        selection_scratch,
                    )
                    break
            layout_width = result_width if fixed else width
            layout = _PayloadLayout.create(
                layout_width, short_tokens, batch_size, fixed_columns=fixed
            )
            output = torch.empty(layout.size, dtype=torch.int32, device=device)
            ranking = (
                None if fixed else torch.empty((1, capacity), dtype=torch.float32, device=device)
            )
            if launch:
                for request_index in range(batch_size):
                    if ranking is not None:
                        beam_state_ops._rank_final_beams_kernel[((capacity + 255) // 256,)](
                            completed_scores[request_index : request_index + 1],
                            completed_lengths[request_index],
                            completed_reasons[request_index],
                            0,
                            ranking,
                            CAPACITY=capacity,
                            MAX_TOKENS=short_tokens,
                            length_penalty=length_penalty,
                            BLOCK=256,
                        )
                    member_offset = _CONTROL_WORDS + request_index * layout.member_stride
                    beam_state_ops._pack_final_beams_kernel[(result_width,)](
                        selected,
                        state.num_completed[request_index : request_index + 1],
                        completed_tokens[request_index],
                        completed_scores[request_index],
                        completed_parents[request_index],
                        completed_lengths[request_index],
                        completed_reasons[request_index],
                        history_tokens[request_index],
                        history_parents[request_index],
                        output[member_offset:],
                        WIDTH=width,
                        STEPS=short_tokens,
                        RESULT_WIDTH=result_width,
                        ROW_STRIDE=layout.row_stride,
                        ROW_BLOCK=triton.next_power_of_2(2 * short_tokens),
                        FIXED_COLUMNS=fixed,
                    )

    def _warmup_short_reset(self, short_tokens: int, capacity: int) -> None:
        from vllm_gr.ops.cuda import beam_state as beam_state_ops

        state = self.beam.state
        width = int(state.beam_width)
        batch_size = len(self.bindings)
        excluded = {
            "sequence",
            "beam_scores",
            "max_new_tokens_tensor",
            "stop_token_ids",
            "num_stop_tokens",
            "ignore_stop_tokens",
        }
        rows: list[tuple[torch.Tensor, int, bool]] = []
        decision = state.decision
        if len(self.beam.runners) == 1:
            runner = self.beam.runners[0]
            for name, value in runner._state.items():
                if name in excluded:
                    continue
                if name in ("history_token_ids", "history_parent_ids"):
                    size = short_tokens * width
                elif name.startswith("completed_"):
                    size = capacity
                else:
                    size = int(value.numel())
                rows.append((value, size, name == "completed_scores"))
            for value in (decision.sequence, decision.beam_scores, decision.group_token_num):
                sliced = value[runner.state_index]
                rows.append((sliced, int(sliced.numel()), False))
        else:
            for name, value in vars(state).items():
                if not isinstance(value, torch.Tensor) or name in excluded:
                    continue
                sliced = value[:batch_size]
                if not sliced.is_contiguous():
                    return
                if name in ("history_token_ids", "history_parent_ids"):
                    size = batch_size * short_tokens * width
                elif name.startswith("completed_"):
                    size = batch_size * capacity
                else:
                    size = int(sliced.numel())
                rows.append((sliced, size, name == "completed_scores"))
            for value in (decision.sequence, decision.beam_scores, decision.group_token_num):
                sliced = value[:batch_size]
                if not sliced.is_contiguous():
                    return
                rows.append((sliced, int(sliced.numel()), False))
        tensors = tuple(row[0] for row in rows)
        sizes = tuple(row[1] for row in rows)
        starts = [0]
        for size in sizes:
            starts.append(starts[-1] + (size + 255) // 256)
        beam_state_ops._reset_session_state_kernel[(starts[-1],)](
            tensors,
            sizes,
            tuple(starts),
            tuple(row[2] for row in rows),
            BLOCK=256,
            num_warps=4,
        )

    def _warmup_workspace_candidates(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Populate the reserved candidate workspace once for all warmup launches."""
        candidate_width = int(self.tokens.shape[1])
        pattern = torch.arange(candidate_width, dtype=torch.int32, device=self.tokens.device)
        self.tokens.copy_(pattern.unsqueeze(0).expand_as(self.tokens))
        self.scores.zero_()
        self.valid.fill_(True)
        return self.tokens, self.scores, self.valid

    def _configured_width_schedule(
        self,
    ) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None, int | None]:
        """Request width defaults derived from the configured deployment schedule."""
        options = self.gr_settings
        widths = getattr(options, "beam_width", None)
        candidates = getattr(options, "candidate_width", None)
        if not widths or not candidates:
            return None, None, None
        retained = tuple(int(width) for width in widths)
        expanded = tuple(int(width) for width in candidates)
        dynamic, per_parent = request_width_schedules(retained, expanded)
        if per_parent is not None and per_parent == dynamic:
            per_parent = None
        scalar_k = scalar_candidate_width(retained, expanded)
        return dynamic, per_parent, scalar_k

    def _warmup_candidate_geometries(
        self,
    ) -> tuple[tuple[bool, int, int, int | None], ...]:
        """Reachable (Prefill, rows, K, decode_step) stage shapes.

        The Decode step is part of the slice-order cache key, so distinct steps
        must be exercised even when their rows and K match.
        """
        batch_size = len(self.bindings)
        state = self.beam.state
        workspace_k = int(self.tokens.shape[1])
        dynamic, per_parent, scalar_k = self._configured_width_schedule()
        decode_steps = max(int(state.max_new_tokens) - 1, 0)
        if dynamic is None and per_parent is None:
            prefill = (True, batch_size, workspace_k, None)
            if getattr(self.gr_settings, "topk_select", None) == "flash_sliced":
                # The slice-order cache key includes the Decode step, so warm
                # each step even though the fixed rows and K are identical.
                decodes = tuple(
                    (False, batch_size * int(state.beam_width), workspace_k, step)
                    for step in range(decode_steps)
                )
            else:
                decodes = ((False, batch_size * int(state.beam_width), workspace_k, 0),)
            return (prefill, *decodes)
        output0 = int(dynamic[0]) if dynamic is not None else int(state.beam_width)
        k0 = stage_candidate_width(output0, scalar_k, per_parent, 0)
        stages: list[tuple[bool, int, int, int | None]] = [(True, batch_size, int(k0), None)]
        schedule = dynamic if dynamic is not None else per_parent
        assert schedule is not None
        for stage_index in range(1, len(schedule)):
            if stage_index > decode_steps:
                break
            if dynamic is not None:
                input_width = int(dynamic[stage_index - 1])
                output_width = int(dynamic[stage_index])
            else:
                input_width = output_width = int(state.beam_width)
            top_k = stage_candidate_width(output_width, scalar_k, per_parent, stage_index)
            stages.append((False, batch_size * input_width, int(top_k), stage_index - 1))
        return tuple(stages)

    def _warmup_decode_bind_widths(self) -> tuple[int, ...]:
        """Configured Decode input widths plus the fixed startup width."""
        from vllm_gr.v1.worker.gr_context import _get_gr_config

        state_width = int(self.beam.state.beam_width)
        dynamic, _, _ = self._configured_width_schedule()
        widths: list[int] = []
        if dynamic is not None:
            for width in dynamic[:-1]:
                value = int(width)
                if value not in widths:
                    widths.append(value)
        # Requests shaped by an extra startup-captured graph width run Decode
        # at that width, so its bind specialization must be warm as well.
        for width in _get_gr_config(self.worker).beam_graph_widths or ():
            value = int(width)
            if value not in widths:
                widths.append(value)
        if state_width not in widths:
            widths.append(state_width)
        return tuple(widths)

    def _warmup_prepared_for_width(
        self, prepared: PreparedGRInputs, step: int, width: int
    ) -> PreparedGRInputs:
        """Prepared metadata whose Decode view consumes ``width`` parent rows."""
        current = BeamBatchExecutionView.from_stage_metadata(prepared.metadata)
        if current.input_width == width:
            return prepared
        m = prepared.metadata
        params = m.beam_params
        max_tokens = int(params.max_tokens)
        widths = (
            list(params.dynamic_beam_widths)
            if params.dynamic_beam_widths is not None
            else [int(params.beam_width)] * max_tokens
        )
        if len(widths) < max_tokens:
            widths.extend([int(params.beam_width)] * (max_tokens - len(widths)))
        widths = widths[:max_tokens]
        widths[step] = int(width)
        beam_params = msgspec.structs.replace(params, dynamic_beam_widths=tuple(widths))
        metadata = replace(
            m,
            stage_index=step + 1,
            decode_step=step,
            beam_params=beam_params,
        )
        view = BeamBatchExecutionView.from_stage_metadata(metadata)
        if isinstance(prepared, PreparedGRInputs):
            return PreparedGRInputs(
                metadata,
                prepared.binding,
                prepared.staging_slot,
                prepared.layout,
                view,
            )
        return replace(prepared, metadata=metadata, batch_view=view)

    def profile_final_output_scratch(self) -> None:
        """Allocate the capture-path buffers during profiling without JIT.

        Actual capture builds a temporary ``GPUBeamFinalOutput`` and warms the
        unconstrained Top-K path; mirroring both allocations here keeps the
        profiled peak memory equal to the capture peak the KV budget is sized
        against, without compiling any kernel.
        """
        previous = self.previous
        if previous is None:
            raise RuntimeError("Final output scratch allocation requires stage metadata")
        # Mirror admit(): the final output's ranking and selection buffers are
        # allocated before Prefill, so they are still live when Decode allocates
        # logits. Hold the larger general-layout output across candidate and
        # short-budget profiling so the profiled peak covers that simultaneity.
        output = self._warmup_final_output(previous)
        if getattr(getattr(output, "layout", None), "fixed_columns", False) is True:
            del output
            output = self._warmup_final_output(previous, include_parent_beam_indices=True)
        self._warmup_candidates(previous, launch=False)
        self._warmup_shorter_budgets(previous, launch=False)

    def _warmup_final_output(
        self,
        previous: GRStageMetadata,
        *,
        include_parent_beam_indices: bool = False,
        length_penalty: float | None = None,
    ) -> GPUBeamFinalOutput:
        capture_options = previous.output_options
        options = BeamOutputOptions(
            num_return_sequences=self._warmup_result_width(),
            include_stop_token=capture_options.include_stop_token,
            include_cumulative_logprob=capture_options.include_cumulative_logprob,
            include_parent_beam_indices=include_parent_beam_indices,
        )
        params = previous.beam_params
        if length_penalty is not None:
            params = msgspec.structs.replace(params, length_penalty=length_penalty)
        return GPUBeamFinalOutput(self, self.bindings, params, options)

    def _warmup_result_width(self) -> int:
        """Effective return width a default request resolves to at this deployment."""
        configured = self.gr_settings.result_width
        if configured is None:
            return int(self.beam.state.beam_width)
        return int(configured)

    def _warmup_stage_boundaries(self, previous: GRStageMetadata) -> None:
        """Compile the fused stage-boundary helpers the capture path bypasses."""
        state = self.beam.state
        batch_size = len(self.bindings)
        # Device control rows are padded to 16 bytes, so production slots share
        # one Triton pointer specialization. Warm each alignment a slot can
        # present once; a packed layout would still cover both.
        warmed: set[int] = set()
        for slot in range(self.device_control.shape[0]):
            control = self.device_control[slot, 0]
            alignment = control.data_ptr() % 16
            if alignment in warmed:
                continue
            warmed.add(alignment)
            snapshot_admit_control_cuda(state.num_generated_tokens, control, batch_size)
            prepare_prefill_stage_cuda(
                num_generated=state.num_generated_tokens,
                control=control,
                temperatures=self.temperatures,
                prefixes=self.prefixes,
                batch_size=batch_size,
                temperature=float(previous.beam_params.temperature),
            )
            write_stage_control_cuda(
                state.num_generated_tokens,
                state.is_finished,
                state.error_code,
                control,
                batch_size,
            )

    def _warmup_decode_bind(self, step: int, width: int | None = None) -> None:
        """Bind Decode inputs for ``step`` at a configured input width."""
        prepared = getattr(self, "prepared", None)
        if prepared is None or getattr(self, "metadata", None) is None:
            return
        if width is not None and width != int(self.beam.state.beam_width):
            prepared = self._warmup_prepared_for_width(prepared, step, width)
        bind_device_inputs(prepared, self, decode_step=step)

    def _warmup_probe(
        self, rows: int, layout: tuple[torch.Tensor, torch.Event], device: torch.device
    ) -> torch.Tensor | None:
        probe = torch.zeros((rows, int(layout[0].shape[0])), dtype=layout[0].dtype, device=device)
        return probe if projection_accepts(probe, layout[0]) else None

    def _warmup_logits_width(self, vocab_size: int) -> int:
        """Native padded vocabulary width that serving logits retain as row stride."""
        head = getattr(getattr(self.worker, "model", None), "lm_head", None)
        if head is not None:
            padded = getattr(head, "num_embeddings_padded", None)
            if type(padded) is int and padded >= vocab_size:
                return padded
        try:
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                DEFAULT_VOCAB_PADDING_SIZE,
                pad_vocab_size,
            )
        except ImportError:
            return vocab_size
        padding = getattr(head, "padding_size", DEFAULT_VOCAB_PADDING_SIZE)
        if type(padding) is not int or padding <= 0:
            padding = DEFAULT_VOCAB_PADDING_SIZE
        return max(int(pad_vocab_size(vocab_size, padding)), vocab_size)

    def _warmup_candidate_outputs(
        self, rows: int, top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Contiguous output views for one warmup geometry, reusing reserved storage."""

        def view(base: torch.Tensor) -> torch.Tensor:
            if tuple(base.shape) == (rows, top_k):
                return base
            flat = base.view(-1)
            count = rows * top_k
            if count <= flat.numel():
                return flat[:count].view(rows, top_k)
            return torch.empty((rows, top_k), dtype=base.dtype, device=base.device)

        counts = self.counts[:rows]
        if counts.shape[0] != rows:
            flat_counts = self.counts.view(-1)
            counts = (
                flat_counts[:rows]
                if rows <= flat_counts.numel()
                else torch.empty((rows,), dtype=self.counts.dtype, device=self.counts.device)
            )
        return view(self.tokens), view(self.scores), view(self.valid), counts

    def _warmup_candidates(self, previous: GRStageMetadata, *, launch: bool = True) -> None:
        """Compile (or only allocate) the unconstrained vocabulary Top-K path."""
        if self.backend is not None:
            return
        state = self.beam.state
        device = state.device
        layout = self._head_layout
        temperature = float(previous.beam_params.temperature)
        unit_temperature = temperature in (0, 1)
        flash_temperature_ok = unit_temperature or 0 <= temperature <= 1
        logits_dtype = (
            getattr(self.worker.model_config, "head_dtype", None) or self.worker.model_config.dtype
        )
        dynamic_schedule, per_parent_schedule, _ = self._configured_width_schedule()
        profile_dynamic = not launch and (
            dynamic_schedule is not None or per_parent_schedule is not None
        )
        profile_candidates: dict[
            tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        # Prefill consumes one row per request and always uses the full-vocabulary
        # path (``execute`` clears ``self.hidden`` for Prefill). Decode consumes
        # one row per parent Beam and may slice. Warm each configured stage with
        # the deployed (rows, K) geometry while Forward capture stays full-width.
        for prefill, rows, top_k, decode_step in self._warmup_candidate_geometries():
            hidden: torch.Tensor | None = None
            cols = 0
            if not prefill and self._head_slice_request and layout is not None:
                cols = self.head_slice_cols(rows)
                if cols:
                    hidden = self._warmup_probe(rows, layout, device)
            if hidden is not None and layout is not None:
                if profile_dynamic:
                    self._profile_dynamic_candidates(rows, top_k, device, profile_candidates)
                scratch = self._unconstrained_scratch(top_k, int(layout[0].shape[1]), device)
                self._active_slice_cols = cols
                if launch:
                    outputs = self._warmup_candidate_outputs(rows, top_k)
                    self._select_from_hidden_slices(
                        hidden,
                        rows,
                        top_k,
                        scratch,
                        outputs[:3],
                        outputs[3],
                        decode_step=decode_step,
                        observe_order=False,
                        warm_flash_fallback=True,
                    )
                else:
                    # Mirror the slice tile the capture path holds alongside
                    # the retained Top-K scratch without launching a GEMM.
                    self._head_buffers.slice_buffer(rows, cols)
                self._active_slice_cols = 0
            else:
                vocab_size = int(self.worker.model_config.get_vocab_size())
                fallback_cols = 0
                if (
                    not prefill
                    and self._head_slice_request
                    and layout is not None
                    and self._head_buffers.can_project_wide(rows)
                ):
                    # A valid temperature outside Flash support disables Flash
                    # Wide and falls back to vocabulary slicing for this shape.
                    fallback_cols = self.head_slice_cols(rows, flash_temperature_ok=False)
                if not prefill and layout is not None and self._head_buffers.can_project_wide(rows):
                    # Wide Decode projects directly into the reserved shared
                    # buffer; reuse it instead of allocating a second full matrix.
                    logits = self._head_buffers.full_buffer(rows)
                    if logits is None:
                        raise RuntimeError("Flash Wide logits storage is unavailable")
                    logits.zero_()
                else:
                    padded_width = self._warmup_logits_width(vocab_size)
                    logits = torch.zeros((rows, padded_width), dtype=logits_dtype, device=device)
                    if padded_width != vocab_size:
                        logits = logits[:, :vocab_size]
                # Mirror sample(): the dynamic candidate buffers are allocated
                # while logits is live, before the Top-K scratch is rebuilt.
                if profile_dynamic:
                    self._profile_dynamic_candidates(rows, top_k, device, profile_candidates)
                scratch = self._unconstrained_scratch(top_k, vocab_size, device)
                if launch:
                    outputs = self._warmup_candidate_outputs(rows, top_k)
                    unconstrained_topk_out(
                        logits,
                        self.temperatures[:rows],
                        top_k,
                        scratch,
                        outputs[0],
                        outputs[1],
                        outputs[2],
                        outputs[3],
                        unit_temperature=unit_temperature,
                        allow_scaled_flash=flash_temperature_ok,
                    )
                    selector = getattr(scratch, "select", None) or getattr(
                        self.gr_settings, "topk_select", None
                    )
                    if selector == "flash" and unit_temperature:
                        # Regular Flash skips the local kernel on unit
                        # temperatures. A valid non-unit temperature falls back
                        # to the local kernel with a per-row temperature count,
                        # so warm that fallback for every eligible Flash shape,
                        # not only single-row Prefill.
                        unconstrained_topk_out(
                            logits,
                            self.temperatures[:rows],
                            top_k,
                            scratch,
                            outputs[0],
                            outputs[1],
                            outputs[2],
                            outputs[3],
                            unit_temperature=False,
                            allow_scaled_flash=flash_temperature_ok,
                        )
                    if (
                        selector == "flash_wide"
                        and unit_temperature
                        and not prefill
                        and not fallback_cols
                    ):
                        # Flash Wide disables scaled Flash for a non-unit
                        # temperature, falling back to full-vocabulary i64
                        # selection on the shared wide buffer even when slicing
                        # is disabled. Warm that fallback so a first warm
                        # request adds no variants.
                        unconstrained_topk_out(
                            logits,
                            self.temperatures[:rows],
                            top_k,
                            scratch,
                            outputs[0],
                            outputs[1],
                            outputs[2],
                            outputs[3],
                            unit_temperature=False,
                            allow_scaled_flash=False,
                        )
                    if fallback_cols and layout is not None:
                        probe = self._warmup_probe(rows, layout, device)
                        if probe is not None:
                            self._active_slice_cols = fallback_cols
                            self._select_from_hidden_slices(
                                probe,
                                rows,
                                top_k,
                                scratch,
                                outputs[:3],
                                outputs[3],
                                decode_step=decode_step,
                                observe_order=False,
                                warm_flash_fallback=False,
                                flash_enabled=False,
                            )
                            self._active_slice_cols = 0
                elif fallback_cols and layout is not None:
                    probe = self._warmup_probe(rows, layout, device)
                    self._head_buffers.slice_buffer(rows, fallback_cols)
                    _ = probe
                elif fallback_cols:
                    self._head_buffers.slice_buffer(rows, fallback_cols)
                # Drop the monolithic logits before the next geometry allocates
                # its own, so consecutive full-vocabulary Decode steps never hold
                # two [rows, vocab] matrices at once.
                del logits
        self._head_buffers.release_slice()
        self._head_buffers.release_full()
        self._active_slice_cols = 0

    def _profile_dynamic_candidates(
        self,
        rows: int,
        top_k: int,
        device: torch.device,
        cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> None:
        """Retain the candidate tensors ``GPUDynamicBeam.candidate_buffers`` caches."""
        key = (rows, top_k)
        if key in cache:
            return
        cache[key] = (
            torch.empty(key, dtype=torch.int32, device=device),
            torch.empty(key, dtype=torch.float32, device=device),
            torch.empty(key, dtype=torch.bool, device=device),
        )

    def _unconstrained_scratch(
        self, top_k: int, vocab_size: int, device: torch.device
    ) -> UnconstrainedTopKScratch:
        selector = self.gr_settings.topk_select
        if selector == "flash_sliced" and self._head_slice_request != SLICE_AUTO:
            selector = "i64"
        flash_logits = self.beam.workspace.flash_logits
        key = (top_k, vocab_size, selector, self.gr_settings.topk_keep, id(flash_logits))
        scratch = self.unconstrained_topk_scratch
        if scratch is None or getattr(self, "_unconstrained_scratch_key", None) != key:
            scratch = allocate_unconstrained_topk_scratch(
                batch_size=len(self.bindings) * self.beam.state.beam_width,
                vocab_size=vocab_size,
                top_k=top_k,
                device=device,
                keep_limit=self.gr_settings.topk_keep,
                select=selector,
                flash_logits=flash_logits,
            )
            self.unconstrained_topk_scratch = scratch
            self._unconstrained_scratch_key = key
        return scratch


# The upstream base is intentionally outside the explicit mypy boundary.
class AsyncGRRetireOutput(AsyncModelRunnerOutput):  # type: ignore[misc]
    """Release proof is constructed only after GPU work and output consumers drain."""

    def __init__(self, owner: GPUBeamStageRunner, metadata: GRRetireMetadata) -> None:
        self.owner, self.metadata = owner, metadata
        self._lock = Lock()
        self._output = None

    def get_kv_connector_output(self) -> None:
        return None

    def get_output(self) -> ModelRunnerOutput:
        with self._lock:
            if self._output is not None:
                return self._output
            owner = self.owner
            with owner.control_drained:
                owner.control_drained.wait_for(lambda: not any(owner.control_busy))
            owner.release(
                owner.binding,
                consumer_done=owner.final_output.consumer_done(owner),
            )
            if not owner.closed or owner.beam.workspace.execution_owner is owner:
                raise RuntimeError("Asynchronous scheduling Worker release did not complete")
            m = self.metadata
            out = GRModelRunnerOutput(req_ids=[])
            setattr(
                out,
                GR_RETIRE_RESULT_ATTR,
                GRRetireResult(m.session_id, m.owner_generation, m.retire_id, True),
            )
            self._output = out
            # Startup graph capture releases its dummy owner directly and
            # never reaches this real-retirement path. Schedule only after a
            # serving session has fully drained and released its resources,
            # so the one-shot freeze covers lazily-created persistent state
            # without being consumed by the startup dummy session.
            from vllm_gr.v1.worker.gr_gc import (
                schedule_warmup_gc_freeze,
            )

            schedule_warmup_gc_freeze()
            return out


def execute_gr_retirement(worker: Any, scheduler_output: Any) -> AsyncGRRetireOutput:
    metadata = getattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR)
    if (
        not isinstance(metadata, GRRetireMetadata)
        or scheduler_output.total_num_scheduled_tokens
        or scheduler_output.num_scheduled_tokens
        or getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None)
        or metadata.session_id not in scheduler_output.finished_req_ids
    ):
        raise ValueError("invalid Asynchronous scheduling retirement control frame")
    previous: AsyncGRRetireOutput | None = getattr(worker, "_gr_retirement_output", None)
    if previous is not None and previous.metadata == metadata:
        return previous
    owner: GPUBeamStageRunner | None = getattr(worker, "_gr_gpu_stage_runner", None)
    if owner is None or owner.closed:
        raise RuntimeError("Asynchronous scheduling retirement has no matching live Worker owner")
    result = owner.request_release(metadata)
    # Preserve the native finished_req_ids cleanup entry, without Forward or sampling.
    owner.hooks.prefill_stage_fence()
    owner.hooks.consume_retirement_state(scheduler_output, owner.bindings)
    worker._gr_retirement_output = result
    return result


def get_stage_runner(
    worker: Any,
    scheduler_output: Any,
    *,
    hooks_type: CudaStageHooksType,
    for_startup_capture: bool = False,
) -> GPUBeamStageRunner:
    """Validate and construct hooks before admitting sessions to Worker resources."""
    existing = getattr(worker, "_gr_gpu_stage_runner", None)
    if existing is not None:
        validate_stage_hooks_type(existing.hooks, hooks_type)
    if existing is not None and not existing.closed:
        if getattr(worker, "constraint_backend", None) is not existing.backend:
            raise ValueError("GR constraint backend binding changed before session release")
        return cast(GPUBeamStageRunner, existing)
    dispatch_session = validate_dispatch_session(scheduler_output)
    stages = validate_dispatch(scheduler_output, session=dispatch_session)
    (m,) = stages
    from vllm_gr.v1.attention.backends.cuda.context import create_beam_context
    from vllm_gr.v1.worker.gr_context import _get_gr_config

    cfg = _get_gr_config(worker)
    capacity = GRExecutionCapacity(cfg.beam_max_width)
    capacity.validate(m.beam_params)
    if m.execution_capacity is not None and m.execution_capacity != capacity:
        raise ValueError("Scheduler and Worker Asynchronous scheduling execution capacities differ")
    parallel = worker.parallel_config
    if (
        torch.device(worker.device).type != "cuda"
        or not worker.vllm_config.scheduler_config.async_scheduling
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or getattr(parallel, "decode_context_parallel_size", 1) != 1
        or getattr(parallel, "prefill_context_parallel_size", 1) != 1
        or worker.speculative_config is not None
        or worker.model_config.dtype not in (torch.float16, torch.bfloat16)
        or cfg.beam_max_width != m.beam_params.beam_width
        or cfg.beam_max_decode_steps < m.beam_params.max_tokens
    ):
        raise ValueError(
            "persistent GR requires CUDA async, TP/PP/DP=1, FP16/BF16 and matching capacity"
        )
    backend = getattr(worker, "constraint_backend", None)
    current = current_backend(backend)
    unconstrained = configured_constraint_mode(cfg) is ConstraintMode.NONE
    if not unconstrained and (backend is None or not isinstance(current, CUDAConstraintBackend)):
        raise ValueError("persistent GR requires a loaded canonical CUDA Constraint Table")
    has_live_graphs = _has_live_decode_graphs(worker)
    if (
        existing is not None
        and (existing.graph is not None or has_live_graphs)
        and existing.backend is not None
        and existing.backend is not backend
    ):
        raise ValueError(
            "Asynchronous scheduling captured constraint/model binding cannot change after startup"
        )
    if backend is not None and (
        not current.is_ready
        or current.info.table_metadata.vocab_size != worker.model_config.get_vocab_size()
        or any(table.device != worker.device for table in current.tables())
    ):
        raise ValueError("constraint backend is not ready or its model/device binding differs")
    candidate_width = resolve_candidate_width(cfg)
    # A request-level per-stage K schedule overrides the configured scalar K.
    required_top_k = max(m.beam_params.per_parent_beam_widths or (candidate_width,))
    if backend is not None and (
        current.info.max_rows
        < hooks_type.required_constraint_rows(len(m.request_ids), cfg.beam_max_width)
        or current.info.max_top_k < required_top_k
    ):
        raise ValueError(
            "constraint backend capacity is smaller than requested Beam or candidate widths"
        )
    if (
        worker.model_config.is_encoder_decoder
        or worker.model_config.is_hybrid
        or worker.supports_mm_inputs
        or getattr(worker, "lora_config", None) is not None
        or getattr(worker.vllm_config, "kv_transfer_config", None) is not None
    ):
        raise ValueError("persistent GR requires a text decoder without LoRA or KV transfer")
    if len(worker.kv_cache_config.kv_cache_groups) != 1:
        raise ValueError("persistent GR requires one uniform KV group")
    from vllm_gr.v1.attention.backends.beam_attn import BeamAttentionImpl

    layers = worker.compilation_config.static_forward_context
    for group in worker.kv_cache_config.kv_cache_groups:
        for name in group.layer_names:
            impl = getattr(layers.get(name), "impl", None)
            if not isinstance(impl, BeamAttentionImpl):
                raise ValueError(  # noqa: TRY004
                    "persistent GR requires Beam Attention on every KV layer"
                )
            # Packed beam queries do not preserve sliding-window positions
            # across the prefix/suffix split. No window is stored as (-1, -1).
            if impl.sliding_window != (-1, -1):
                raise ValueError(
                    "persistent GR split attention does not support sliding-window attention: "
                    f"{name} (window={impl.sliding_window})"
                )
    head_size = worker.model_config.get_head_size()
    if (
        head_size <= 0
        or head_size & (head_size - 1)
        or getattr(worker.model_config, "quantization", None) is not None
        or worker.cache_config.cache_dtype
        not in ("auto", str(worker.model_config.dtype).removeprefix("torch."))
    ):
        raise ValueError(
            "persistent GR requires unquantized FP16/BF16 KV and a power-of-two head size"
        )
    if getattr(worker, "_beam_postprocess_workspaces", None) is None:
        raise ValueError("persistent GR requires prewarmed Beam postprocess workspace")
    if getattr(worker, "_beam_sessions", {}):
        raise ValueError("another Beam session owns the Worker")
    workspace = worker._beam_postprocess_workspaces.require(
        BeamPostprocessWorkspaceKey(cfg.beam_max_width, candidate_width, worker.model_config.dtype)
    )
    view = BeamBatchExecutionView.from_stage_metadata(m)
    trie_count = current.info.table_metadata.trie_count if current is not None else 1
    trie_ids = None
    if m.session_init is not None:
        trie_ids = tuple(item.trie_id for item in m.session_init.items)
        if any(type(root) is not int or not 0 <= root < trie_count for root in trie_ids):
            raise ValueError("trie_id is outside the loaded constraint table")
    elif for_startup_capture:
        # Capture has no user request. Seed the same persistent selector buffers
        # with Trie 0; real sessions replace their contents before execution.
        trie_ids = (0,) * view.batch_size
    elif trie_count > 1:
        raise ValueError("multi-trie execution requires the initial batch request")
    context = getattr(worker, "_beam_context", None)
    if context is None:
        context = create_beam_context(worker, cfg, max_batch=max(SUPPORTED_BATCH_SIZES))
        worker._beam_context = context
    if (
        context.registry.num_active_sessions
        or getattr(context, "_gr_execution_owner", None) is not None
        or workspace.execution_owner is not None
    ):
        raise ValueError("another Beam execution owns the registry or shared workspace")
    if (
        context.max_batch != workspace.max_batch
        or context.max_beams < m.beam_params.beam_width
        or context.max_decode_steps < m.beam_params.max_tokens
        or context.max_batch < view.batch_size
    ):
        raise ValueError("existing Beam context and workspace capacity are incompatible")
    # Check live storage before resetting state or allocating new sessions.
    # The key covers every pool and shared buffer; validating the final slot
    # also checks capacity for all contiguous request-major rows.
    # Do this before reuse_adapter so rejection cannot leave partially reset state.
    resource_key = BeamSearchRunner.validate_resources(
        context,
        workspace,
        beam_width=m.beam_params.beam_width,
        max_new_tokens=m.beam_params.max_tokens,
        kv_slot=view.batch_size - 1,
    )
    resources_match = existing is not None and all(
        runner._resource_key == resource_key for runner in existing.beam.runners
    )
    if (
        existing is not None
        and (existing.graph is not None or has_live_graphs)
        and not resources_match
    ):
        raise ValueError("captured Beam resource addresses or layouts changed")
    # Startup capture persists the key its Decode graphs were captured against.
    # Adapter eviction (OOM/exception) clears `existing` but leaves the live
    # graph bindings, so the address check must still fire on the next admission
    # even though the drained owner is gone.
    if for_startup_capture:
        worker._gr_captured_resource_key = resource_key
    if (
        existing is None
        and has_live_graphs
        and getattr(worker, "_gr_captured_resource_key", None) is not None
        and worker._gr_captured_resource_key != resource_key
    ):
        raise ValueError("captured Beam resource addresses or layouts changed")
    # The graph captures the adapter's fixed Forward and attention buffers,
    # not the request-local Beam state or its effective token budget.
    from vllm_gr.v1.worker.cuda.gpu_dynamic_beam import (
        GPUDynamicBeam,
        discard_dynamic_graphs,
        uses_dynamic_beam,
    )

    dynamic_requested = uses_dynamic_beam(m.beam_params)
    # Captures refer to an adapter's input/attention buffers. Keep one drained
    # adapter per B instead of replacing those addresses on every B transition.
    # A new schedule or resource binding invalidates the whole bounded cache.
    cache_enabled = (
        (
            getattr(cfg, "beam_adapter_cache_enabled", False)
            or (hooks_type.persistent_graph_install and len(cfg.deployment.beam_batch_sizes) > 1)
        )
        and not getattr(worker.model_config, "enforce_eager", False)
        and getattr(cfg, "beam_graph_enabled", False)
    )
    cache = getattr(worker, "_gr_gpu_stage_runner_cache", {})
    cache_key = (
        hooks_type,
        id(context),
        id(workspace),
        id(context.decision),
        id(backend),
        resource_key,
        m.beam_params.beam_width,
        view.dynamic_beam_widths,
        dynamic_requested,
    )
    cache_matches = cache_enabled and (
        getattr(worker, "_gr_gpu_stage_runner_cache_key", None) == cache_key
    )
    if cache_matches and view.batch_size in cache:
        existing = cache[view.batch_size]
        resources_match = all(
            runner._resource_key == resource_key for runner in existing.beam.runners
        )
    existing_dynamic = getattr(existing, "dynamic", None)
    reuse_adapter = (
        existing is not None
        and existing.closed
        and resources_match
        and (existing_dynamic is not None) == dynamic_requested
        and existing.beam.layout.dynamic_beam_widths == view.dynamic_beam_widths
        and existing.beam.state.beam_width == m.beam_params.beam_width
        and existing.beam.session.context is context
        and existing.beam.workspace is workspace
        and existing.beam.state.decision is context.decision
        and len(getattr(existing.beam, "runners", ())) == view.batch_size
        and all(
            runner._scratch_owner is workspace.state_scratch for runner in existing.beam.runners
        )
    )
    # Construction can reject an incomplete implementation or raise from its
    # initializer. Do it before invalidating graphs, resetting shared state or
    # reserving sessions, so the same Worker can admit a subsequent request.
    # A reused adapter retains its original hooks instance.
    hooks = None if reuse_adapter else hooks_type(worker)
    cache_cleared = False
    if (cache and not cache_matches) or (
        cache_matches and cache.get(view.batch_size) is existing and not reuse_adapter
    ):
        # A cached owner still has to pass every original compatibility check.
        # V2 shares worker-owned fixed inputs across all (B, W) shapes, so
        # replacing the adapter cache does not invalidate captured graphs.
        if not hooks_type.uses_shared_worker_inputs:
            discard_dynamic_graphs(worker, context)
        cache.clear()
        cache_cleared = True
    reuse_beam = (
        reuse_adapter
        and existing is not None
        and existing.beam.state.max_new_tokens == m.beam_params.max_tokens
        and existing.beam.state.stop_token_ids_config == m.beam_params.stop_token_ids
        and existing.beam.state.ignore_stop_tokens_config == m.beam_params.ignore_stop_tokens
        and existing.beam.state.candidate_width == candidate_width
    )
    if reuse_beam:
        assert existing is not None
        existing.beam.reset_for_session()
        state = existing.beam.state
    else:
        if existing is not None and (
            reuse_adapter or cache_cleared or existing not in cache.values()
        ):
            # Retire the drained adapter's old state only when this adapter is
            # being reused or discarded. A cached adapter for another batch
            # stays live so it can be restored on the next switch.
            existing.beam = None
            existing.constraint_steps = None
        try:
            state = BeamSearchState(
                context.decision,
                beam_width=m.beam_params.beam_width,
                max_new_tokens=m.beam_params.max_tokens,
                stop_token_ids=m.beam_params.stop_token_ids,
                ignore_stop_tokens=m.beam_params.ignore_stop_tokens,
                # Completed-result storage is sized from the engine's K (W when K
                # is unset): the widest candidate row any stage can produce.  With
                # K unset the view's ``candidate_top_k`` is only this stage's output
                # width, which would undersize a schedule that widens later.
                candidate_width=candidate_width,
            )
        except torch.OutOfMemoryError:
            torch.accelerator.empty_cache()
            if existing is not None:
                if getattr(worker, "_gr_gpu_stage_runner", None) is existing:
                    worker._gr_gpu_stage_runner = None
                cache.pop(view.batch_size, None)
            raise
        except Exception:
            # Any failure after the old state was dropped leaves a partially
            # reset adapter; evict it the same way so a later request constructs
            # a fresh owner instead of tripping over the missing state.
            if existing is not None:
                if getattr(worker, "_gr_gpu_stage_runner", None) is existing:
                    worker._gr_gpu_stage_runner = None
                cache.pop(view.batch_size, None)
            raise
    if hooks_type.uses_shared_worker_inputs:
        _prune_shared_stage_pools(worker, context, view)
    elif (
        not reuse_adapter
        and not cache_matches
        and not cache_cleared
        and (existing_dynamic is not None or dynamic_requested)
    ):
        discard_dynamic_graphs(worker, context)
    sessions = []
    bindings = []
    for item_index, (request_id, prompt_tokens) in enumerate(
        zip(view.request_ids, view.num_prompt_tokens_by_request)
    ):
        slot = context.registry.allocate(request_id, m.beam_params.beam_width, prompt_tokens)
        if slot != item_index:
            raise RuntimeError("GR batch requires contiguous request-major KV slots")
        session = BeamSearchSession(request_id, slot, context)
        session.begin_session(
            m.beam_params.beam_width,
            prompt_tokens,
            decision_index=item_index,
            reset_decision=not reuse_beam,
        )
        sessions.append(session)
        bindings.append(
            BeamRequestBinding(m.session_id, item_index, request_id, item_index, slot, item_index)
        )
    session_tuple = tuple(sessions)
    binding_tuple = tuple(bindings)
    if reuse_beam:
        assert existing is not None
        for runner, session in zip(existing.beam.runners, session_tuple):
            runner.rebind_session(session)
        beam = existing.beam
        beam.layout = view
    else:
        runners = tuple(
            BeamSearchRunner(
                session,
                state,
                workspace,
                state_index=index,
                workspace_index=index,
            )
            for index, session in enumerate(session_tuple)
        )
        beam = BeamBatchSearchRunner(runners, view)
    if reuse_adapter:
        assert existing is not None
        adapter = existing
        adapter.beam, adapter.bindings, adapter.backend = beam, binding_tuple, backend
        adapter.binding, adapter.batch_view = binding_tuple[0], view
        adapter.previous, adapter.pending = None, None
        adapter._dispatch_session, adapter._validated_dispatch = None, None
        adapter.closed, adapter.cancelled = False, False
        adapter.terminal_release_requested = False
        adapter.terminal_cleanup_pending = False
        adapter.execution_error = None
        adapter.prepared = None
        adapter.constraint_steps = beam.state.num_generated_tokens[: view.batch_size]
        adapter.configure_trie_ids(trie_ids)
        context._gr_execution_owner = adapter
        workspace.execution_owner = adapter
    else:
        assert hooks is not None
        hooks.prepare_new_adapter(view)
        adapter = GPUBeamStageRunner(
            worker, beam, binding_tuple, backend, hooks=hooks, trie_ids=trie_ids
        )
    if dynamic_requested:
        if adapter.dynamic is None:
            adapter.dynamic = GPUDynamicBeam(adapter)
        else:
            adapter.dynamic.reset()
        adapter.prefixes = workspace.prefix_token_ids[: view.batch_size].reshape(
            view.batch_size * view.beam_width, -1
        )
    worker._beam_sessions = {
        binding.native_request_id: session for binding, session in zip(binding_tuple, session_tuple)
    }
    worker._gr_gpu_stage_runner = adapter
    if cache_enabled:
        if (
            getattr(cfg, "beam_adapter_cache_enabled", False)
            or view.batch_size in cfg.deployment.beam_batch_sizes
        ):
            cache[view.batch_size] = adapter
        worker._gr_gpu_stage_runner_cache = cache
        worker._gr_gpu_stage_runner_cache_key = cache_key
    elif hasattr(worker, "_gr_gpu_stage_runner_cache_key"):
        del worker._gr_gpu_stage_runner_cache_key
    adapter._dispatch_session = dispatch_session
    adapter._validated_dispatch = (scheduler_output, stages, dispatch_session)
    return cast(GPUBeamStageRunner, adapter)


def cancel_finished_stage(worker: Any, finished: Collection[str]) -> None:
    owner = getattr(worker, "_gr_gpu_stage_runner", None)
    if owner is not None and not owner.closed and owner.binding.native_request_id in finished:
        owner.cancel(owner.binding)


def execute_cuda_stage(
    worker: Any,
    scheduled: Any,
    original: Callable[..., Any],
    *args: Any,
    hooks_type: CudaStageHooksType,
    **kwargs: Any,
) -> Any:
    owner = get_stage_runner(worker, scheduled, hooks_type=hooks_type)
    try:
        return owner.execute(scheduled, original, *args, **kwargs)
    except Exception as error:
        owner.execution_error = error
        raise


def _stage_graph_status(worker: Any) -> dict[str, Any]:
    graph = getattr(worker, "_beam_decode_graph", None)
    runtime = getattr(worker, "_gr_v2_runtime", None)
    failures = (
        getattr(runtime, "startup_failures", None)
        if runtime is not None
        else getattr(worker, "_gr_decode_capture_failures", None)
    )
    shape_failures = (
        getattr(runtime, "startup_shape_failures", None) if runtime is not None else None
    )
    return {
        "captured": graph.captured_shapes() if graph is not None else [],
        "fallback": {str(batch): "capture_unsupported" for batch in sorted(failures or {})},
        "fallback_shapes": {
            f"{batch}x{width}": "capture_unsupported"
            for batch, width in sorted(shape_failures or {})
        },
    }


def cuda_graph_runtime_stats(worker: Any) -> dict[str, Any]:
    """Return CUDA Beam Decode captured (batch_size, beam_width) pairs."""
    graph = getattr(worker, "_beam_decode_graph", None)
    bindings = getattr(graph, "_bindings", None)
    if not isinstance(bindings, dict):
        return {}
    return {
        "captured_shapes": sorted({(int(sig.batch_size), int(sig.beam_width)) for sig in bindings})
    }
