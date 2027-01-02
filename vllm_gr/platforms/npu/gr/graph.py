# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve the device graph inputs once, before profiling or capture."""

from __future__ import annotations

from vllm_ascend_native.graph.manager import AscendGraphManager, GraphSettings
from vllm_gr.config.beam_widths import SUPPORTED_BEAM_WIDTH_SCHEDULE_STEPS
from vllm_gr.config.models import (
    TRIE_TABLE_FORMAT,
    parse_cached_prefill_spec,
    runtime_constraint_table,
)
from vllm_gr.engine.startup import building_offline_llm
from vllm_gr.models import projection_capabilities
from vllm_gr.v1.beam.admission import beam_execution_batch_limit
from vllm_gr.v1.worker.prefill_graph_common import get_default_buckets

from .options import beam_capacity
from .runtime import use_offline_beam_kernels


def build_graph_manager(runner, gr, options, *, constrained=False):
    config = runner.vllm_config
    deployment = gr.deployment
    table = runtime_constraint_table(gr)
    # Bind exactly D-1 suffix slots even if the deployment allows longer requests.
    depth = (
        gr.constraint_depth
        if table is not None and table.format == TRIE_TABLE_FORMAT
        else gr.beam_max_decode_steps
    )
    widths = gr.beam_graph_widths or ()
    if gr.constraint_depth not in SUPPORTED_BEAM_WIDTH_SCHEDULE_STEPS:
        widths = ()  # The manager always includes the fixed deployment width.
    scheduler = config.scheduler_config
    logical_limit = min(beam_execution_batch_limit(scheduler), scheduler.max_num_batched_tokens)
    settings = GraphSettings(
        max_batch=beam_capacity(gr, scheduler)[0],
        batch_sizes=tuple(b for b in deployment.beam_batch_sizes if b <= logical_limit),
        prefill_kv_bound=deployment.prefill_kv_bound,
        steps=max(0, depth - 1),
        widths=widths,
        decode_graphs=gr.beam_graph_active,
        width=gr.beam_max_width,
        batch=gr.beam_graph_batch_size,
        prefill_buckets=tuple(get_default_buckets(config))
        if deployment.prefill_graph_enabled
        else (),
        bsnd_specs=deployment.npu_bsnd_capture_specs,
        cached_specs=tuple(
            map(parse_cached_prefill_spec, deployment.npu_cached_prefill_specs or ())
        ),
        generation=gr.constraint_depth if table is not None and table.enabled else 1,
        offline=building_offline_llm(),
        offline_beam=use_offline_beam_kernels(config),
        user_kv=gr.user_kv.enabled,
        repeat_prefill_shapes=gr.user_kv.repeat_prefill_shapes,
        user_kv_max_blocks=gr.user_kv.max_blocks or 0,
        prefix_caching=deployment.prefix_policy != "off",
        piecewise_supported=lambda: projection_capabilities(runner.get_model()).piecewise_capture,
    )
    return AscendGraphManager(runner, settings, options, constrained=constrained)
