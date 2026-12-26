# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Fixed-address CUDA Beam workspaces, prewarming, and model-load accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import wraps
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger

from vllm_gr.v1.beam.batch_contracts import SUPPORTED_BEAM_BATCH_SIZES

if TYPE_CHECKING:
    from vllm_gr.ops.cuda.beam_radix_topk import BeamRadixScratch
    from vllm_gr.ops.cuda.beam_state import BeamStateScratch
    from vllm_gr.v1.worker.cuda.beam_selection_graph import (
        BeamSelectionGraph,
    )
    from vllm_gr.v1.worker.cuda.decode_selection import DecodeSelection

logger = init_logger(__name__)

_BEAM_POSTPROCESS_LOAD_PATCH_MARKER = "_vllm_gr_beam_postprocess_load_patched"


def _validate_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class BeamPostprocessWorkspaceKey:
    """Shape/dtype identity for one fixed-address postprocess workspace.

    The CUDA kernels have exact contiguous shape contracts.  In particular, a
    top-left ``[:width, :top_k]`` slice of a larger two-dimensional bucket is
    not contiguous, so a request may only use a workspace whose width/top-k
    exactly match its operator geometry.  ``logits_dtype`` is part of the key
    even though the operator outputs are int32/fp32; this prevents an fp16
    warmup from silently standing in for a bf16 deployment.
    """

    beam_width: int
    top_k: int
    logits_dtype: torch.dtype


@dataclass(slots=True)
class BeamPostprocessWorkspace:
    """Runner-owned fixed storage for one CUDA Beam postprocess geometry.

    This object is scratch/output storage only.  It deliberately owns no
    decode-step counter, request identity, or continuation state; the existing
    ``BeamDecisionBuffers`` remain the source of cumulative cross-step state.
    Keeping this distinction explicit prevents an allocation optimization from
    growing into a second Beam lifecycle protocol.

    The first dimension is always ``max_batch``.  Runtime code takes leading
    batch slices, while tests can construct ``max_batch=2`` even though the
    current Worker-level Beam context accepts one active session.
    """

    key: BeamPostprocessWorkspaceKey
    max_batch: int
    max_decode_steps: int
    device: torch.device

    # Constrained Top-K outputs: [Bmax, W, K] / [Bmax, W].
    topk_token_ids: torch.Tensor
    topk_scores: torch.Tensor
    topk_valid_mask: torch.Tensor
    topk_valid_counts: torch.Tensor

    # Device inputs for constrained Top-K.
    prefix_token_ids: torch.Tensor
    temperatures: torch.Tensor

    # BeamSearchGroup outputs: [Bmax, W] and fixed sequence extent.
    selected_token_ids: torch.Tensor
    selected_parent_ids: torch.Tensor
    selected_scores: torch.Tensor
    selected_flat_indices: torch.Tensor
    next_sequence: torch.Tensor

    # Caller-owned hierarchical selection ping-pong buffers.
    selection_scratch: Any

    # Optional persistent-runner scratch, allocated once when the runner binds.
    # Ordinary postprocess callers retain their existing allocations and ABI.
    state_scratch: BeamStateScratch | None = None
    execution_owner: Any = None

    # Shared by all Decode batch sizes, allocated before KV sizing.
    decode_logits: torch.Tensor | None = None
    combine_slices: bool = False
    transposed_head: torch.Tensor | None = None
    decode_selections: dict[tuple[int, int], DecodeSelection] = field(default_factory=dict)
    auto_group: bool = False
    eager_radix: bool = False
    terminal_radix: bool = False
    graph_radix: bool | None = None

    # Request-local selection runs serially on the owning stream. Each graph
    # binds one input row while sharing the same output scratch.
    radix_scratch: BeamRadixScratch | None = None
    selection_graphs: dict[int, BeamSelectionGraph] = field(default_factory=dict)

    @classmethod
    def allocate(
        cls,
        *,
        max_batch: int,
        beam_width: int,
        top_k: int,
        max_decode_steps: int,
        device: torch.device | str,
        logits_dtype: torch.dtype,
        enable_radix_topk: bool = False,
    ) -> BeamPostprocessWorkspace:
        """Allocate every tensor once; callers retain the returned object."""

        _validate_positive_int("max_batch", max_batch)
        _validate_positive_int("beam_width", beam_width)
        _validate_positive_int("top_k", top_k)
        _validate_positive_int("max_decode_steps", max_decode_steps)

        resolved_device = torch.device(device)
        from vllm_gr.ops.cuda.beam_selection import allocate_beam_selection_scratch

        key = BeamPostprocessWorkspaceKey(beam_width, top_k, logits_dtype)
        candidate_shape = (max_batch, beam_width, top_k)
        beam_shape = (max_batch, beam_width)
        sequence_shape = (max_batch, beam_width, max_decode_steps)

        def device_empty(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=resolved_device)

        # Group selects W winners from W*K candidates.  Its scratch is the
        # largest selection scratch needed by the worker-specific terminal
        # reorder as well, so no second final-step allocation is necessary.
        selection_scratch = allocate_beam_selection_scratch(
            max_batch,
            beam_width,
            top_k,
            beam_width,
            resolved_device,
        )
        radix_scratch = None
        if enable_radix_topk:
            from vllm_gr.ops.cuda.beam_radix_topk import allocate_beam_radix_scratch

            radix_scratch = allocate_beam_radix_scratch(
                1, beam_width, top_k, beam_width, resolved_device
            )

        return cls(
            key=key,
            max_batch=max_batch,
            max_decode_steps=max_decode_steps,
            device=resolved_device,
            topk_token_ids=device_empty(candidate_shape, torch.int32),
            topk_scores=device_empty(candidate_shape, torch.float32),
            topk_valid_mask=device_empty(candidate_shape, torch.bool),
            topk_valid_counts=device_empty(beam_shape, torch.int32),
            prefix_token_ids=device_empty((max_batch, beam_width, 3), torch.int32),
            temperatures=device_empty(beam_shape, torch.float32),
            selected_token_ids=device_empty(beam_shape, torch.int32),
            selected_parent_ids=device_empty(beam_shape, torch.int32),
            selected_scores=device_empty(beam_shape, torch.float32),
            selected_flat_indices=device_empty(beam_shape, torch.int32),
            next_sequence=device_empty(sequence_shape, torch.int32),
            selection_scratch=selection_scratch,
            radix_scratch=radix_scratch,
        )

    def device_tensors(self) -> tuple[torch.Tensor, ...]:
        scratch = self.selection_scratch
        tensors: tuple[torch.Tensor, ...] = (
            self.topk_token_ids,
            self.topk_scores,
            self.topk_valid_mask,
            self.topk_valid_counts,
            self.prefix_token_ids,
            self.temperatures,
            self.selected_token_ids,
            self.selected_parent_ids,
            self.selected_scores,
            self.selected_flat_indices,
            self.next_sequence,
            scratch.local_scores,
            scratch.local_flat_indices,
            scratch.merge_scores,
            scratch.merge_flat_indices,
        )
        if self.state_scratch is not None:
            tensors += self.state_scratch.device_tensors()
        if self.decode_logits is not None:
            tensors += (self.decode_logits,)
        if self.transposed_head is not None:
            tensors += (self.transposed_head,)
        if self.radix_scratch is not None:
            tensors += self.radix_scratch.device_tensors()
        return tensors

    @property
    def device_memory_bytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in self.device_tensors())


class BeamPostprocessWorkspacePool:
    """Prewarmed workspace buckets; request-time creation is intentionally absent."""

    def __init__(self) -> None:
        self._buckets: dict[BeamPostprocessWorkspaceKey, BeamPostprocessWorkspace] = {}
        self.constrained_budget: int | None = None

    def add(self, workspace: BeamPostprocessWorkspace) -> None:
        if workspace.key in self._buckets:
            raise ValueError(f"duplicate Beam postprocess workspace bucket {workspace.key}")
        self._buckets[workspace.key] = workspace

    def require(self, key: BeamPostprocessWorkspaceKey) -> BeamPostprocessWorkspace:
        try:
            return self._buckets[key]
        except KeyError as exc:
            raise KeyError(
                f"Beam postprocess workspace {key} was not prewarmed; "
                "the hot path is not allowed to allocate a bucket"
            ) from exc

    @property
    def keys(self) -> tuple[BeamPostprocessWorkspaceKey, ...]:
        return tuple(self._buckets)

    @property
    def uses_flash_slices(self) -> bool:
        return any(
            plan.backend == "flash_sliced"
            for workspace in self._buckets.values()
            for plan in workspace.decode_selections.values()
        )

    @property
    def device_memory_bytes(self) -> int:
        """Return the device storage owned by all prewarmed buckets."""

        return sum(workspace.device_memory_bytes for workspace in self._buckets.values())


def initialize_beam_postprocess_workspaces(
    runner,
    *,
    max_batch: int | None = None,
):
    """Prewarm the configured CUDA Beam postprocess bucket on ``runner``.

    V1 reserves the largest supported logical batch so every admitted size
    reuses the same fixed-address state and selection storage.
    """

    device = torch.device(getattr(runner, "device", "cpu"))
    if device.type != "cuda":
        return None

    from vllm_gr.config import resolve_candidate_width
    from vllm_gr.config.models import ConstraintMode, configured_constraint_mode
    from vllm_gr.v1.worker.cuda.decode_shapes import admitted_decode_batch_sizes
    from vllm_gr.v1.worker.gr_context import _get_gr_config

    gr_cfg = _get_gr_config(runner)
    width = gr_cfg.beam_max_width
    if not bool(gr_cfg.beam_worker_decision) or width is None:
        return None
    candidate_width = resolve_candidate_width(gr_cfg)
    enable_radix_topk = gr_cfg.enable_radix_topk is True

    context = getattr(runner, "_beam_context", None)
    # The Beam context is created later, on the first admitted batch, with
    # max_batch=max(SUPPORTED_BEAM_BATCH_SIZES); the workspace built here must
    # match it or the stage runner rejects the session as incompatible.
    default_max_batch = max(SUPPORTED_BEAM_BATCH_SIZES)
    resolved_max_batch = (
        int(max_batch)
        if max_batch is not None
        else int(getattr(context, "max_batch", default_max_batch))
    )
    model_config = getattr(runner, "model_config", None)
    dtype = getattr(model_config, "dtype", None)
    if not isinstance(dtype, torch.dtype):
        raise RuntimeError(
            f"CUDA Beam postprocess workspace requires model_config.dtype, got {dtype!r}"
        )
    # A head_dtype override changes the runtime logits dtype, so selection
    # would reject a shared Flash buffer allocated in the model dtype.
    head_dtype = getattr(model_config, "head_dtype", None)
    logits_dtype_matches = head_dtype is None or head_dtype == dtype

    deployment = gr_cfg.deployment
    unconstrained = configured_constraint_mode(gr_cfg) is ConstraintMode.NONE
    auto_radix = (
        gr_cfg.enable_radix_topk == "auto"
        and unconstrained
        and gr_cfg.beam_max_decode_steps > 1
        and 1 < width <= 1024
        and 1 <= candidate_width <= 1024
        and torch.version.hip is None
    )
    key = BeamPostprocessWorkspaceKey(int(width), int(candidate_width), dtype)
    existing = getattr(runner, "_beam_postprocess_workspaces", None)
    if existing is not None:
        workspace = existing.require(key)
        if (
            workspace.max_batch != resolved_max_batch
            or workspace.max_decode_steps != int(gr_cfg.beam_max_decode_steps)
            or (not auto_radix and (workspace.radix_scratch is not None) != enable_radix_topk)
            or (auto_radix and not workspace.auto_group)
        ):
            raise RuntimeError(
                "prewarmed Beam postprocess workspace geometry changed after "
                "initialization; rebuilding fixed-address buffers is forbidden"
            )
        return existing

    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=resolved_max_batch,
        beam_width=int(width),
        top_k=int(candidate_width),
        max_decode_steps=int(gr_cfg.beam_max_decode_steps),
        device=device,
        logits_dtype=dtype,
        enable_radix_topk=enable_radix_topk,
    )
    if auto_radix:
        from vllm_gr.ops.cuda.beam_radix_topk import allocate_beam_radix_scratch
        from vllm_gr.v1.worker.cuda.beam_selection_graph import calibrate_group

        workspace.auto_group = True
        try:
            workspace.radix_scratch = allocate_beam_radix_scratch(
                1, int(width), int(candidate_width), int(width), device
            )
            inputs = (
                workspace.selected_scores[0],
                workspace.topk_scores[0],
                workspace.topk_valid_mask[0],
                workspace.selection_scratch,
                workspace.radix_scratch,
            )
            if gr_cfg.beam_max_decode_steps > 2:
                workspace.eager_radix, _ = calibrate_group(*inputs, capture=False)
            workspace.terminal_radix, _ = calibrate_group(*inputs, capture=False, terminal=True)
        except torch.OutOfMemoryError:
            workspace.radix_scratch = None
            workspace.eager_radix = False
            logger.warning("Insufficient memory for optional Radix selection, using hierarchical")
    plan_projection = (
        gr_cfg.beam_max_decode_steps > 1
        and deployment.head_slice == "auto"
        and torch.version.hip is None
    )
    if (
        plan_projection
        and unconstrained
        and logits_dtype_matches
        and dtype in (torch.bfloat16, torch.float16)
    ):
        from vllm_gr.v1.worker.cuda.head_projection import unconstrained_head_weight
        from vllm_gr.v1.worker.cuda.postprocess_policy import (
            projection_budget,
            reserve_decode_logits,
        )

        weight = unconstrained_head_weight(runner)
        if weight is not None and weight.dtype == dtype:
            batch_sizes = admitted_decode_batch_sizes(
                gr_cfg, runner.vllm_config.scheduler_config, max_batch=resolved_max_batch
            )
            if batch_sizes:
                layout = None
                tune = (
                    deployment.topk_keep == "auto"
                    and deployment.head_slice_min_rows is None
                    and deployment.head_slice_max_mb != 0
                )
                needs_layout = max(batch_sizes) * int(width) >= deployment.legacy_slice_min_rows
                if tune and needs_layout:
                    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
                        _get_unconstrained_head_layout,
                    )

                    head = runner.model.lm_head
                    cached = getattr(head, "_gr_unconstrained_head_layout", None)
                    layout = _get_unconstrained_head_layout(runner)
                    if cached is None and layout is not None:
                        # Created outside the native model-load measurement.
                        workspace.transposed_head = layout[0]
                budget = projection_budget(runner, weight.device, deployment)
                calibration: dict[int, int] = {}
                logits, combine = reserve_decode_logits(
                    weight,
                    batch_sizes,
                    int(width),
                    candidate_width,
                    deployment,
                    budget,
                    calibration=calibration if layout is not None else None,
                )
                workspace.decode_logits = logits
                workspace.combine_slices = combine
                if tune and (layout is not None or not needs_layout):
                    from vllm_gr.v1.worker.cuda.decode_selection import (
                        calibrate_workspace,
                    )

                    if layout is None:
                        transposed = weight.t()
                    else:
                        transposed, ready = layout
                        torch.cuda.current_stream(weight.device).wait_event(ready)
                    workspace.decode_selections = calibrate_workspace(
                        runner.model.lm_head,
                        getattr(model_config, "model", ""),
                        transposed,
                        logits,
                        batch_sizes,
                        int(width),
                        candidate_width,
                        combine,
                        calibration,
                    )
                logger.info(
                    "CUDA Beam Decode projection: %d bytes (budget %d), combine_slices=%s",
                    workspace.decode_logits.nbytes,
                    budget,
                    workspace.combine_slices,
                )
    pool = BeamPostprocessWorkspacePool()
    if plan_projection and not unconstrained:
        from vllm_gr.v1.worker.cuda.head_projection import eligible_head
        from vllm_gr.v1.worker.cuda.postprocess_policy import projection_budget

        if eligible_head(runner, allow_fp32_output=True) is not None:
            pool.constrained_budget = projection_budget(runner, device, deployment)
    pool.add(workspace)
    runner._beam_postprocess_workspaces = pool
    logger.info(
        "vllm-gr: prewarmed CUDA Beam postprocess workspace "
        "(batch=%d, width=%d, top_k=%d, dtype=%s, device_bytes=%d)",
        resolved_max_batch,
        width,
        candidate_width,
        dtype,
        workspace.device_memory_bytes,
    )
    return pool


def make_load_model_with_beam_postprocess_workspace(original):
    """Initialize fixed Beam postprocess storage after model weights load."""

    if getattr(original, _BEAM_POSTPROCESS_LOAD_PATCH_MARKER, False):
        return original

    @wraps(original)
    def load_model_with_beam_postprocess_workspace(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        workspace_pool = initialize_beam_postprocess_workspaces(self)
        if workspace_pool is not None:
            from vllm_gr.v1.worker.cuda.slice_order_cache import prepare_slice_cache

            prepare_slice_cache(self)
            # The pool is allocated after native load_model has measured the
            # model weights, but before Worker memory profiling.  Treat its
            # device storage as model-owned memory so KV-cache capacity is not
            # computed from bytes that are already permanently resident.
            self.model_memory_usage = int(getattr(self, "model_memory_usage", 0)) + int(
                workspace_pool.device_memory_bytes
            )
        return result

    setattr(
        load_model_with_beam_postprocess_workspace,
        _BEAM_POSTPROCESS_LOAD_PATCH_MARKER,
        True,
    )
    return load_model_with_beam_postprocess_workspace
