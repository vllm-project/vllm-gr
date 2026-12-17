# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Prepare the persistent stage execution view for shared Beam Forward capture."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch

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


def _capture_batches(
    worker: Any,
    batches: tuple[int, ...],
    *,
    hooks_type: CudaStageHooksType,
    allow_eager_fallback: bool,
    profile_only: bool = False,
) -> dict[int, str]:
    from vllm_gr.v1.attention.backends.beam_prefix_calibrate import (
        ensure_prefix_calibration,
    )

    # Measure or load the device-local prefix cost model before Beam capture.
    # The probe needs the GPU to itself and degrades to no calibration on failure.
    ensure_prefix_calibration(worker)
    failures = {}
    radix_capture_rows: dict[tuple[int, int], bool] | None = None if profile_only else {}
    for batch in batches:
        error = _capture_batch(
            worker,
            batch,
            hooks_type=hooks_type,
            allow_eager_fallback=allow_eager_fallback,
            radix_capture_rows=radix_capture_rows,
            profile_only=profile_only,
        )
        if error is not None:
            failures[batch] = error
    if radix_capture_rows:
        captured = sum(radix_capture_rows.values())
        logger.info(
            "Radix selection startup capture: captured_rows=%d, eager_rows=%d",
            captured,
            len(radix_capture_rows) - captured,
        )
    return failures


def _capture_batch(
    worker: Any,
    batch_size: int,
    *,
    hooks_type: CudaStageHooksType,
    allow_eager_fallback: bool,
    radix_capture_rows: dict[tuple[int, int], bool] | None = None,
    profile_only: bool = False,
) -> str | None:
    """Capture the explicit batch selected by the V2 entry point."""
    from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeCaptureUnsupported
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        _batch_finished,
        get_stage_runner,
    )
    from vllm_gr.v1.worker.gr_context import (
        _get_gr_config,
    )

    cfg = _get_gr_config(worker)
    width = cfg.beam_max_width
    GRExecutionCapacity(width)
    sessions = getattr(worker, "_beam_sessions", {})
    if sessions:
        raise RuntimeError("Asynchronous scheduling startup capture requires drained Beam sessions")
    worker._beam_sessions = sessions
    name = "__async_scheduling_startup_capture__"
    request_ids = (
        (name,) if batch_size == 1 else tuple(f"{name}_{index}" for index in range(batch_size))
    )
    # Reuse the largest existing startup owner. The compiler needs the serving
    # history stride and completed capacity, even though capture only runs one
    # Decode forward. Smaller batches use a prefix of the same row layouts.
    pool = getattr(worker, "_beam_postprocess_workspaces", None)
    warmup_size = getattr(pool, "kernel_warmup_batch", 0)
    warmup_batch = warmup_size == batch_size
    steps = cfg.beam_max_decode_steps if warmup_batch else 2
    result_width = cfg.deployment.result_width or width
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
        beam_params=BeamBatchParams(width, steps, 0.0, (), True),
        output_options=BeamOutputOptions(result_width, True, True, True),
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
                is_last_stage=steps == 2,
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
            if warmup_batch and not profile_only:
                from vllm_gr.v1.worker.cuda.gr_inputs import bind_device_inputs

                # Finished rows give capture its usual zero inputs and inactive
                # mask while loading the actual Decode binding kernels. A
                # new session resets the state before reusing this owner.
                owner.beam.state.is_finished[:batch_size].fill_(True)
                bind_device_inputs(owner.prepared, owner)
            else:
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
            if warmup_size and not profile_only:
                owner.warmup_slice_projection()
            # Profile the same state size but only compile against the final
            # owner's addresses, outside graph capture and before release.
            if warmup_batch and not profile_only:
                from vllm_gr.v1.worker.cuda.beam_final_output import GPUBeamFinalOutput

                for runner in owner.beam.runners:
                    runner.warmup_kernels()
                # Admission takes the token maximum before Prefill can launch.
                # Load both control reductions using read-only capture rows.
                state = owner.beam.state
                state.num_generated_tokens[:batch_size].amax()
                _batch_finished(state.is_finished[:batch_size], state.error_code[:batch_size])
                output = GPUBeamFinalOutput(owner, owner.bindings, m.beam_params, m.output_options)
                output.warmup_kernels(owner)
                if result_width >= 64:
                    # The fixed-column layout uses a different Top-K capacity and pack kernel.
                    output.reset(
                        owner,
                        owner.bindings,
                        m.beam_params,
                        BeamOutputOptions(result_width, True, True, False),
                    )
                    output.warmup_kernels(owner)
                logger.info("Warmed CUDA Beam kernels for %d rows and %d steps", batch_size, steps)
            workspace = owner.beam.workspace
            if workspace.radix_scratch is not None:
                for runner in owner.beam.runners:
                    if graph is not None and graph.ready:
                        runner.capture_radix_selection()
                    if radix_capture_rows is not None:
                        row = runner.workspace_index
                        # Batch sizes reuse workspace rows, and a larger batch
                        # can successfully retry a previously refused capture.
                        radix_capture_rows[id(workspace), row] = row in workspace.radix_graphs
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
            "Using eager Decode for B=%d: %s",
            batch_size,
            fallback_error,
        )
        return str(fallback_error)
    if graph is None:
        raise RuntimeError("Decode capture completed without a graph candidate")
    # Publishing is the final step: no serving path can see this graph before
    # the startup owner has been released and its GPU work has completed.
    owner.graph = graph
    return None
