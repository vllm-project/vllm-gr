# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Translate GR settings and bind a single Beam session to the native runner."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

from ..options import beam_capacity, candidate_capacity, prefill_token_budget

replay_error: type[Exception] = UserKVGraphReplayRejected

if TYPE_CHECKING:
    from .runner import SuffixMemoryBudget


def close_attention(runner):
    from vllm_gr.v1.worker.runner import close_gr_attention

    close_gr_attention(runner)


def warmup(runner):
    from .warmup import warmup_beam_ops

    warmup_beam_ops(runner)


def initialize_beam(runner, gr, options, *, output_handler, sid_token_ids):
    from vllm_gr.config.models import runtime_constraint_table
    from vllm_gr.constraints.loader import load_constraint_backend
    from vllm_gr.v1.worker.hot_update import versioned_constraint_table

    from .runner import AscendBeamExecution, prepare_constraint_backend

    assert gr.beam_max_width is not None
    model = runner.vllm_config.model_config
    batch, rows = beam_capacity(gr, runner.vllm_config.scheduler_config)
    table = runtime_constraint_table(gr)
    versioned_table = None
    if table is not None and table.enabled:
        from .warmup import validate_constraint_activation

        # The runner owns the raw backend for cleanup if preparation fails.
        runner.constraint_backend = load_constraint_backend(
            table,
            device=runner.device,
            vocab_size=model.get_vocab_size(),
            dtype=model.dtype,
            max_rows=rows,
        )
        versioned_table = versioned_constraint_table(
            runner,
            runner.constraint_backend,
            prepare_backend=lambda runner, backend: prepare_constraint_backend(
                runner,
                backend,
                stage_lm_head=bool(options.get("stage_lm_head")),
                expected_depth=gr.constraint_depth,
            ),
            validate_activation=validate_constraint_activation,
        )
        runner.constraint_backend = versioned_table
    runner.beam_execution = AscendBeamExecution(
        runner,
        gr,
        options,
        versioned_table,
        sid_token_ids=sid_token_ids,
        output_handler=output_handler,
    )
    candidate_vocab = None
    if versioned_table is None:
        sid_vocab = runner.beam_execution.sid_vocab
        candidate_vocab = (
            model.get_vocab_size()
            if sid_vocab is None
            else max(ids.numel() for ids in sid_vocab.stage_token_ids)
        )
    runner.initialize_postprocessing_workspace(
        candidate_vocab,
        batch=batch,
        rows=rows,
        width=gr.beam_max_width,
        candidates=candidate_capacity(gr),
        steps=gr.beam_max_decode_steps,
    )
    if not model.enforce_eager:
        from ..graph import build_graph_manager

        runner.graph_manager = build_graph_manager(
            runner, gr, options, constrained=versioned_table is not None
        )


def _profiles_trie(runner) -> bool:
    from vllm_gr.config.models import TRIE_TABLE_FORMAT, runtime_constraint_table

    table = runtime_constraint_table(runner.beam_execution.gr_config)
    return table is not None and table.enabled and table.format == TRIE_TABLE_FORMAT


def profile_startup(runner) -> int | None:
    """Profile admitted Trie inputs before persistent KV exists."""
    from vllm_gr.constraints.versioned_table import current_backend

    if not _profiles_trie(runner):
        return None
    backend = current_backend(runner.constraint_backend)
    budget = runner.beam_execution.suffix_memory_budget()
    total = profile_constraint_prefill(runner, backend, budget)
    profile_constraint_decode(runner, budget)
    return total


def profile_constraint_prefill(runner, backend, budget=None) -> int | None:
    """Check eager Prefill with the incoming and retained weights resident."""
    assert runner.beam_execution is not None
    scheduler = runner.vllm_config.scheduler_config
    # Admission reserves the full SID depth and schedules Prefill in one frame.
    prompt_limit = (
        runner.model_config.max_model_len - runner.beam_execution.gr_config.constraint_depth
    )
    batch, _ = beam_capacity(runner.beam_execution.gr_config, scheduler)
    if prompt_limit <= 0:
        return None
    total = min(prefill_token_budget(scheduler), prompt_limit * batch)
    projection = backend.stage_projection
    if budget is not None and _profiles_trie(runner):
        # An out-of-order schedule retains a second, logically ordered page
        # table until Prefill returns. B * width need not be monotonic in B.
        sizes = runner.beam_execution.forward_inputs(budget)
        peak = max(p + s + (table if b > 1 else 0) for b, (p, s, table) in sizes.items())
        runner._profile_tokens(
            total, batch=batch, input_bytes=peak - budget.input_credit, prompt_limit=prompt_limit
        )
        return total
    runner._profile_tokens(
        total,
        batch=batch,
        logits_projection=(
            None if projection is None else lambda hidden: projection.compute_logits(hidden, 0)
        ),
    )
    return total


def profile_constraint_decode(runner, budget: SuffixMemoryBudget) -> None:
    """Check eager Decode with the suffix bank and any reorder scratch live."""

    assert runner.beam_execution is not None
    history = budget.history
    prefix = runner.model_config.max_model_len - runner.beam_execution.gr_config.constraint_depth
    if prefix < 1:
        return
    trie = _profiles_trie(runner)
    inputs = runner.beam_execution.forward_inputs(budget) if trie else {}
    graph = runner.graph_manager
    startup = trie and runner.kv_cache is None
    for (stage, batch), profiles in budget.shapes.items():
        if not stage or (startup and stage != runner.beam_execution.gr_config.constraint_depth - 1):
            continue
        for profile in profiles[:1] if startup else profiles:
            width = profile.width
            if graph is not None and graph.decode_bank(batch, width, history) is not None:
                continue
            # Startup charges suffix storage separately. Reload also pins the
            # in-flight upload. Deduct the probe's table, lengths and positions.
            extra = None
            if trie:
                prefill, session, pages = inputs[batch]
                present = pages + batch * 4 + batch * width * 8
                extra = prefill + session - budget.input_credit - present
            runner._profile_decode_shape(
                batch,
                width,
                history,
                stage - 1,
                prefix,
                () if startup else profile.selection,
                input_bytes=extra,
            )
