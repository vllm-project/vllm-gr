# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Prepare the persistent stage execution view for shared Beam Forward capture."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch

from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    runtime_constraint_table,
)
from vllm_gr.logger import init_logger
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchParams,
    BeamOutputOptions,
)
from vllm_gr.v1.beam.dispatch import (
    GR_STAGE_OUTPUT_ATTR,
    GRDeviceStateRef,
    GRExecutionCapacity,
    GRStageKind,
    GRStageMetadata,
)

if TYPE_CHECKING:
    from vllm_gr.v1.worker.cuda.gpu_stage_hooks import CudaStageHooksType

logger = init_logger(__name__)


def _ordered_capture_shapes(
    batches: tuple[int, ...],
    widths: tuple[int, ...],
) -> tuple[tuple[int, int], ...]:
    """Order startup shapes from largest row count down so native scratch grows first."""
    return tuple(
        sorted(
            ((batch, width) for width in widths for batch in batches),
            key=lambda shape: (shape[0] * shape[1], shape[1], shape[0]),
            reverse=True,
        )
    )


# The dummy capture state is sized by its decode budget, so it is capped at
# the phases postprocess warmup covers (Prefill, non-final and final Decode)
# instead of following gr.max_decode_steps, which is a serving ceiling. Both
# profiling and actual capture share this budget so their peak memory matches.
_WARMUP_DECODE_STEPS = 3


def _decode_budget(cfg: Any) -> int:
    """Bounded Decode budget for the startup capture's dummy Beam state."""
    ceiling = int(cfg.beam_max_decode_steps)
    table = runtime_constraint_table(cfg)
    if table is not None and table.enabled:
        return min(ceiling, int(CONSTRAINT_TABLE_MAX_DECODE_STEPS))
    return min(ceiling, _WARMUP_DECODE_STEPS)


def _capture_batches(
    worker: Any,
    batches: tuple[int, ...],
    *,
    hooks_type: CudaStageHooksType,
    allow_eager_fallback: bool,
    log_radix_summary: bool = True,
    warmup_postprocess: bool = True,
) -> dict[int, str]:
    from vllm_gr.v1.worker.gr_context import _get_gr_config

    max_width = _get_gr_config(worker).beam_max_width
    if max_width is None:
        raise ValueError("Decode startup capture requires beam_max_width")
    failures, _ = _capture_batch_shapes(
        worker,
        batches,
        (max_width,),
        max_width=max_width,
        hooks_type=hooks_type,
        allow_eager_fallback=allow_eager_fallback,
        log_radix_summary=log_radix_summary,
        warmup_postprocess=warmup_postprocess,
    )
    return failures


def _capture_batch_shapes(
    worker: Any,
    batches: tuple[int, ...],
    widths: tuple[int, ...],
    *,
    max_width: int,
    hooks_type: CudaStageHooksType,
    allow_eager_fallback: bool,
    log_radix_summary: bool = True,
    warmup_postprocess: bool = True,
) -> tuple[dict[int, str], dict[tuple[int, int], str]]:
    from vllm_gr.v1.attention.backends.beam_prefix_calibrate import (
        ensure_prefix_calibration,
    )

    # Measure or load the device-local prefix cost model before Beam capture.
    # The probe needs the GPU to itself and degrades to no calibration on failure.
    ensure_prefix_calibration(worker)
    failures: dict[int, str] = {}
    shape_failures: dict[tuple[int, int], str] = {}
    radix_capture_rows: dict[tuple[int, int], bool] | None = {} if log_radix_summary else None
    # Warm up and capture the largest row count (B * W) first across both fixed
    # and dynamic plans so native scratch grows before smaller graphs bind it.
    for batch, width in _ordered_capture_shapes(batches, widths):
        if width == max_width:
            error = _capture_batch(
                worker,
                batch,
                hooks_type=hooks_type,
                allow_eager_fallback=allow_eager_fallback,
                radix_capture_rows=radix_capture_rows,
                warmup_postprocess=warmup_postprocess,
            )
        else:
            # Extra graph widths capture their own Decode graph but reuse the
            # fixed-width postprocess warmup from the max-width shape. Skipping
            # the warmup here also avoids driving GPUDynamicBeam.pack_final with
            # a still-uninitialized dynamic state.
            error = _capture_batch(
                worker,
                batch,
                hooks_type=hooks_type,
                allow_eager_fallback=allow_eager_fallback,
                width=width,
                warmup_postprocess=False,
            )
        if error is not None:
            shape_failures[(batch, width)] = error
            if width == max_width:
                failures[batch] = error
    if radix_capture_rows:
        captured = sum(radix_capture_rows.values())
        logger.info(
            "Radix selection startup capture: captured_rows=%d, eager_rows=%d",
            captured,
            len(radix_capture_rows) - captured,
        )
    # Keep diagnostics, including the first failure, in deployment/config order.
    ordered_failures = {batch: failures[batch] for batch in batches if batch in failures}
    ordered_shape_failures = {
        (batch, width): shape_failures[(batch, width)]
        for width in widths
        for batch in batches
        if (batch, width) in shape_failures
    }
    return ordered_failures, ordered_shape_failures


def _capture_batch(
    worker: Any,
    batch_size: int,
    *,
    hooks_type: CudaStageHooksType,
    allow_eager_fallback: bool,
    width: int | None = None,
    radix_capture_rows: dict[tuple[int, int], bool] | None = None,
    warmup_postprocess: bool = True,
) -> str | None:
    """Capture the explicit batch selected by the V2 entry point."""
    from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeCaptureUnsupported
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        get_stage_runner,
    )
    from vllm_gr.v1.worker.gr_context import (
        _get_gr_config,
    )

    cfg = _get_gr_config(worker)
    max_width = cfg.beam_max_width
    capture_width = max_width if width is None else width
    if max_width is None or capture_width is None or not 1 <= capture_width <= max_width:
        raise ValueError("Decode startup capture width must be within beam_max_width")
    GRExecutionCapacity(max_width)
    sessions = getattr(worker, "_beam_sessions", {})
    if sessions:
        raise RuntimeError("Asynchronous scheduling startup capture requires drained Beam sessions")
    worker._beam_sessions = sessions
    name = "__async_scheduling_startup_capture__"
    request_ids = (
        (name,) if batch_size == 1 else tuple(f"{name}_{index}" for index in range(batch_size))
    )
    budget = _decode_budget(cfg)
    beam_params = (
        BeamBatchParams(max_width, budget, 0.0, (), True)
        if capture_width == max_width
        else BeamBatchParams(
            max_width,
            budget,
            0.0,
            (),
            True,
            dynamic_beam_widths=(capture_width,) * budget,
        )
    )
    m = GRStageMetadata(
        session_id=name,
        dispatch_id=0,
        stage_index=0,
        kind=GRStageKind.PREFILL,
        decode_step=None,
        is_last_stage=False,
        input_device_state=None,
        output_device_state=GRDeviceStateRef(name, 0),
        # The capture includes Decode step 0 after the first Prefill token.
        beam_params=beam_params,
        output_options=BeamOutputOptions(capture_width, True, True, True),
        num_prompt_tokens=batch_size,
        request_ids=request_ids,
        num_prompt_tokens_by_request=(1,) * batch_size,
    )
    scheduled = SimpleNamespace(num_scheduled_tokens=dict.fromkeys(request_ids, 1))
    setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {name: m})
    owner = get_stage_runner(worker, scheduled, hooks_type=hooks_type, for_startup_capture=True)
    owner.previous = m
    # The null block is a safe capture prefix. Real requests replace its
    # contents and actual length while the device table address stays fixed.
    # Both runner surfaces consume the same published KV metadata, without
    # creating a fake entry in native request state.
    graph = None
    fallback_error = None
    try:
        try:
            decode = replace(
                m,
                kind=GRStageKind.DECODE,
                stage_index=1,
                decode_step=0,
                is_last_stage=True,
                input_device_state=GRDeviceStateRef(name, 0),
                output_device_state=GRDeviceStateRef(name, 1),
                kv_blocks=((0,),) * batch_size,
            )
            owner.prepared = owner.prepare_cpu(decode, 0)
            owner._bind_attention(decode)
            # Keep the startup fallback graph at model capacity. Measured
            # length buckets are captured lazily against real request buffers.
            if getattr(getattr(owner, "metadata", None), "prefix_length_bucket", 0):
                assert owner.inputs is not None
                owner.metadata.prefix_length_bucket = 0
                owner.metadata.prefix_max_seq_len = (
                    (owner.inputs.max_model_len + owner.inputs.block_size - 1)
                    // owner.inputs.block_size
                    * owner.inputs.block_size
                )
            owner.input_ids.zero_()
            owner.positions.zero_()
            owner.execution_mask.zero_()
            owner.beam.session.context.decode_step_buf.fill_(-1)
            try:
                graph = owner.capture_forward()
            except BeamDecodeCaptureUnsupported as error:
                if not allow_eager_fallback:
                    raise
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Decode capture did not leave capture mode") from error
                # Failed capture ran on a side stream. Drain it before ending
                # the dummy session; a device error here aborts startup.
                torch.accelerator.synchronize(worker.device)
                fallback_error = error
            workspace = owner.beam.workspace
            if capture_width == max_width and workspace.radix_scratch is not None:
                for runner in owner.beam.runners:
                    if graph is not None and graph.ready:
                        runner.capture_radix_selection()
                    if radix_capture_rows is not None:
                        row = runner.workspace_index
                        # Batch sizes reuse workspace rows, and a later batch
                        # can successfully retry a previously refused capture.
                        radix_capture_rows[id(workspace), row] = row in workspace.radix_graphs
            if warmup_postprocess:
                owner.warmup_postprocess()
            else:
                owner.profile_final_output_scratch()
        finally:
            done = torch.Event()
            done.record()
            owner.release(owner.binding, consumer_done=done)
        if not owner.closed:
            raise RuntimeError("Decode startup resources were not released")
        torch.cuda.current_stream(worker.device).synchronize()
        if graph is not None and not graph.ready:
            raise RuntimeError("Decode capture completed without a ready graph")
    except Exception:
        if graph is not None:
            graph.clear()
        raise

    if fallback_error is not None:
        logger.warning(
            "GR Decode capture unsupported; cleanup and device checks succeeded. "
            "Using eager Decode for B=%d W=%d: %s",
            batch_size,
            capture_width,
            fallback_error,
        )
        return str(fallback_error)
    if graph is None:
        raise RuntimeError("Decode capture completed without a graph candidate")
    # Publishing is the final step: no serving path can see this graph before
    # the startup owner has been released and its GPU work has completed.
    owner.graph = graph
    return None
