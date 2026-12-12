# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Warm the admitted Beam postprocessing shapes before KV memory budgeting."""

from __future__ import annotations

import torch

from vllm_gr.config import resolve_candidate_width
from vllm_gr.constraints.backend import ConstraintOutput
from vllm_gr.v1.beam.admission import beam_execution_batch_limit

from ..beam_state import BeamState, advance_beams
from ..candidates import select_sid_stage_candidates, select_unconstrained_candidates
from .xllm_beam import select_xllm_beams, supports_xllm_beam


def _warmup_shapes(gr, scheduler, workspace):
    deployment = gr.deployment
    budget = scheduler.max_num_batched_tokens
    batches = tuple(
        b
        for b in deployment.beam_batch_sizes
        if b <= min(workspace.max_batch_size, beam_execution_batch_limit(scheduler), budget)
    )
    if not batches:
        return
    schedules = set()
    widths = deployment.beam_width
    if widths is not None:
        candidates = tuple(
            min(k, w) for k, w in zip(deployment.candidate_width, widths, strict=True)
        )
        schedules.add((widths, candidates))

    # A configured capacity may exceed the physical Decode budget. Derive a
    # bounded set of smaller representative widths and warm each legal batch
    # combination, not just the largest batch.
    if widths is None or max(batches) * max(widths[:-1], default=1) > budget:
        steps = gr.beam_max_decode_steps
        cap = min(gr.beam_max_width, resolve_candidate_width(gr))
        representatives = {cap if steps == 1 else min(cap, budget // b) for b in batches}
        for width in representatives:
            candidate_width = (
                gr.beam_candidate_width if deployment.candidate_width is None else None
            ) or width
            schedules.add(((width,) * steps, (candidate_width,) * steps))

    for batch in batches:
        for widths, candidates in sorted(schedules):
            if batch * max(widths[:-1], default=1) <= budget:
                yield batch, widths, candidates


@torch.inference_mode()
def warmup_beam_ops(runner) -> None:
    execution = runner.beam_execution
    workspace = runner.beam_workspace
    if execution is None or workspace is None:
        return
    gr = execution.gr_config
    scheduler = runner.vllm_config.scheduler_config
    for batch, widths, candidate_widths in _warmup_shapes(gr, scheduler, workspace):
        _warmup_shape(runner, batch, widths, candidate_widths)
    runner.synchronize()


def _warmup_shape(runner, batch, widths, candidate_widths) -> None:
    execution = runner.beam_execution
    workspace = runner.beam_workspace
    deployment = execution.gr_config.deployment

    model = runner.vllm_config.model_config
    device = runner.device
    use_xllm = device.type == "npu" and supports_xllm_beam(
        batch,
        widths[0],
        candidate_widths[0],
        widths,
        candidate_widths,
        min(deployment.result_width or widths[-1], widths[-1]),
    )
    dtype = getattr(model, "head_dtype", None) or model.dtype
    sid_vocab = execution.sid_vocab
    projection = execution.projection
    if projection is not None:
        dtype = projection.dtype
    temperatures = torch.ones(1, dtype=torch.float32, device=device)
    state: BeamState | None = None
    for stage, (retained, candidates) in enumerate(zip(widths, candidate_widths, strict=True)):
        input_width = 1 if state is None else state.width
        rows = batch * input_width
        logits = None
        if runner.candidate_workspace is None:
            # Constraint backends already execute their CANN readiness checks.
            selected = ConstraintOutput(
                torch.zeros((rows, candidates), dtype=torch.int32, device=device),
                torch.zeros((rows, candidates), dtype=torch.float32, device=device),
                torch.ones((rows, candidates), dtype=torch.bool, device=device),
            )
        else:
            vocab_size = model.get_vocab_size()
            if sid_vocab is not None:
                vocab_size = (
                    sid_vocab.vocab_size if projection is not None else sid_vocab.full_vocab_size
                )
            logits = torch.zeros((rows, vocab_size), dtype=dtype, device=device)
            if sid_vocab is None:
                selected = select_unconstrained_candidates(
                    logits, temperatures, candidates, workspace=runner.candidate_workspace
                )
            else:
                selected = select_sid_stage_candidates(
                    logits,
                    temperatures,
                    candidates,
                    stage,
                    sid_vocab,
                    compact_logits=projection is not None,
                    workspace=runner.candidate_workspace,
                )
        if use_xllm and state is not None:
            state, _, _ = select_xllm_beams(
                state,
                selected.token_ids,
                selected.logprobs,
                selected.valid_mask,
                is_last=stage == len(widths) - 1,
            )
        else:
            state, _ = advance_beams(
                state,
                selected.token_ids,
                selected.logprobs,
                selected.valid_mask,
                batch_size=batch,
                output_width=retained,
                workspace=workspace,
            )
        del logits
