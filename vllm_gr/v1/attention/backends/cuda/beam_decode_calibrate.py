# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Time native and fused CUDA Beam Decode on private buffers before graph capture."""

from __future__ import annotations

from dataclasses import replace
from statistics import median
from typing import Any

import torch
from vllm import envs
from vllm.logger import init_logger

from vllm_gr.config import GRConfig
from vllm_gr.v1.attention.backends.beam_prefix_policy import (
    PrefixShape,
    available_prefix_versions,
    device_fingerprint,
)
from vllm_gr.v1.attention.backends.cuda import beam_decode_tiles
from vllm_gr.v1.attention.backends.cuda.beam_decode_policy import resolve_beam_decode_plan
from vllm_gr.v1.attention.backends.cuda.beam_decode_profiles import (
    FUSED_CONFIG,
    BeamDecodeCalibration,
    BeamDecodeConfig,
    DecodeContext,
    DecodeGeometry,
    DecodeTimes,
    beam_decode_kv_layout,
    load_decode_calibration,
    store_decode_calibration,
)

logger = init_logger(__name__)
_PREFIX_ANCHORS = (128, 256, 512, 1024, 2048, 4096)
_MAX_INPUT_BYTES = 128 * 1024**2


def _anchor_configs(
    shape: PrefixShape, suffix: int, capability: tuple[int, ...], limit: int
) -> dict[int, BeamDecodeConfig]:
    """Add local anchors for short non-default tiles and both sides of a tile switch."""
    if limit < 1:
        return {}

    def tile(length: int) -> BeamDecodeConfig:
        return beam_decode_tiles.static_fused_config(
            replace(shape, length=length), suffix, capability
        )

    points = {length: tile(length) for length in {min(n, limit) for n in _PREFIX_ANCHORS}}
    for length in (16, 32, 64):
        if length <= limit:
            config = tile(length)
            if config != FUSED_CONFIG:
                points[length] = config
    for boundary in (128, 256):
        if boundary < limit and boundary in points:
            next_tile = tile(boundary + 1)
            if next_tile != points[boundary]:
                points[boundary + 1] = next_tile
    return dict(sorted(points.items()))


def _layer_template(
    worker: Any,
) -> tuple[tuple[DecodeGeometry, int, str], torch.Tensor] | None:
    """Read layout and effective FA from the initialized layers, never their KV values."""
    from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionImpl

    groups = worker.kv_cache_config.kv_cache_groups
    if len(groups) != 1:
        return None
    layers = worker.compilation_config.static_forward_context
    template = None
    for name in groups[0].layer_names:
        layer = layers[name]
        impl = layer.impl
        cache = layer.kv_cache
        if isinstance(cache, list) and len(cache) == 1:
            cache = cache[0]
        if (
            not isinstance(impl, CudaBeamAttentionImpl)
            or not isinstance(cache, torch.Tensor)
            or not cache.is_cuda
            or cache.ndim != 4
            or cache.dtype != worker.model_config.dtype
            or impl.sliding_window != (-1, -1)
            or impl.alibi_slopes is not None
            or impl.sinks is not None
            or impl.logits_soft_cap
        ):
            return None
        key, value = impl._kv_cache_views(cache)
        geometry: DecodeGeometry = (
            str(cache.dtype),
            impl.num_heads,
            impl.num_kv_heads,
            impl.head_size,
            key.shape[1],
        )
        identity = (geometry, impl.vllm_flash_attn_version, beam_decode_kv_layout(key, value))
        if template is None:
            template = (identity, cache)
        elif template[0] != identity:
            return None
    return template


def _probe_curve(
    cache: torch.Tensor,
    shape: PrefixShape,
    suffix: int,
    context: DecodeContext,
    fa_version: int,
    lengths: list[int],
    config: BeamDecodeConfig,
) -> dict[int, DecodeTimes]:
    from vllm_gr.v1.attention.backends.beam_attn_gpu import prefix_attention
    from vllm_gr.v1.attention.backends.beam_fused_decode import fused_beam_decode_attention_
    from vllm_gr.v1.attention.backends.beam_short_suffix import merge_short_suffix_attention
    from vllm_gr.v1.attention.backends.cuda.metadata import CudaBeamAttentionMetadata

    bound, capacity, _ = context
    rows = shape.batch * shape.width
    cols = bound // shape.block_size
    opts: dict[str, Any] = {"device": cache.device, "dtype": cache.dtype}
    ints: dict[str, Any] = {"device": cache.device, "dtype": torch.int32}

    # Match the physical layout, including inter-layer padding. Do not allocate a
    # potentially model-sized backing tensor for a widely strided layer view.
    def pages(length: int) -> int:
        return -(-length // shape.block_size)

    fixed_bytes = (
        2 * rows * (shape.heads + capacity * shape.kv_heads) * shape.dim * cache.element_size()
        + 4 * shape.batch * cols
        + 9 * rows
    )
    budget = min(_MAX_INPUT_BYTES, torch.cuda.mem_get_info(cache.device)[0] // 4)
    inner = 1 + sum((n - 1) * s for n, s in zip(cache.shape[1:], cache.stride()[1:]))
    lengths = [
        length
        for length in lengths
        if (cache.stride(0) >= inner or shape.batch * pages(length) <= cache.shape[0])
        and fixed_bytes
        + ((shape.batch * pages(length) - 1) * cache.stride(0) + inner) * cache.element_size()
        <= budget
    ]
    if not lengths:
        return {}

    max_pages = pages(max(lengths))
    synthetic = torch.empty_strided(
        (shape.batch * max_pages, *cache.shape[1:]), cache.stride(), **opts
    ).fill_(0.125)
    key, value = synthetic.transpose(1, 2).split(shape.dim, dim=-1)
    query = torch.full((rows, shape.heads, shape.dim), 0.25, **opts)
    out = torch.empty_like(query)
    suffix_k = torch.full((1, rows, shape.kv_heads, capacity, shape.dim), 0.25, **opts)
    suffix_v = torch.full_like(suffix_k, 0.5)
    step = torch.full((1,), suffix - 1, **ints)
    mask = torch.ones(rows, device=cache.device, dtype=torch.bool)
    cu = torch.arange(shape.batch + 1, **ints) * shape.width
    seq = torch.full((shape.batch,), lengths[0], **ints)
    table = torch.zeros((shape.batch, cols), **ints)
    table[:, :max_pages].copy_(
        torch.arange(shape.batch * max_pages, **ints).view(shape.batch, max_pages)
    )
    meta = CudaBeamAttentionMetadata(
        num_actual_tokens=rows,
        max_query_len=shape.width,
        query_start_loc=cu,
        max_seq_len=bound,
        seq_lens=seq,
        block_table=table,
        slot_mapping=torch.full((rows,), -1, device=cache.device, dtype=torch.int64),
        prefix_cu_seqlens_q_device=cu,
        prefix_seqlens_kv_device=seq,
        prefix_block_table=table,
        prefix_max_q_len=shape.width,
        prefix_max_seq_len=bound,
    )
    scale = shape.dim**-0.5

    def call(config: BeamDecodeConfig | None) -> None:
        if config is None:
            state = prefix_attention(
                query,
                key,
                value,
                meta,
                scale=scale,
                fa_version=fa_version,
                sliding_window_size=(-1, -1),
                logits_soft_cap=0,
            )
            merge_short_suffix_attention(
                out, query, *state, suffix_k, suffix_v, 0, step, scale, mask
            )
        else:
            fused_beam_decode_attention_(
                output=out,
                query=query,
                prefix_key=key,
                prefix_value=value,
                prefix_block_table=table,
                prefix_lengths=seq,
                cu_query=cu,
                suffix_key=suffix_k,
                suffix_value=suffix_v,
                slot=0,
                decode_step=step,
                active_mask=mask,
                beam_width=shape.width,
                scale=scale,
                config=config,
            )

    graphs = []
    stream = torch.cuda.current_stream(cache.device)
    # Each graph has the same persistent addresses across anchors. Replaying
    # several calls per event pair amortizes graph submission and timer overhead.
    calls_per_graph = 4
    for variant_config in (None, config):
        call(variant_config)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(calls_per_graph):
                call(variant_config)
        graphs.append(graph)

    costs: dict[int, DecodeTimes] = {}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for length in lengths:
        seq.fill_(length)
        samples: list[list[float]] = [[], []]
        for graph in graphs:
            graph.replay()
        for trial in range(3):
            for i in range(len(graphs)):
                variant = (i + trial) % len(graphs)
                start.record()
                graphs[variant].replay()
                end.record()
                end.synchronize()
                samples[variant].append(start.elapsed_time(end) * 1000 / calls_per_graph)
        costs[length] = DecodeTimes(median(samples[0]), median(samples[1]), config)
    return costs


def _initialize(worker: Any) -> BeamDecodeCalibration | None:
    cfg = GRConfig.from_vllm_config(worker.vllm_config)
    if (
        not cfg.enable_fused_beam_decode
        or not cfg.enable_short_suffix_attention
        or cfg.beam_decode_policy != "auto"
        or not cfg.beam_max_width
        or cfg.beam_max_decode_steps < 2
        or envs.VLLM_BATCH_INVARIANT
    ):
        return None
    template = _layer_template(worker)
    if template is None:
        return None
    (geometry, fa_version, layout), cache = template
    dtype, heads, kv_heads, dim, block = geometry
    fingerprint = device_fingerprint(cache.device.index)
    capability = tuple(fingerprint["capability"])
    if fa_version not in available_prefix_versions(cache.device.index):
        return None
    base = PrefixShape(1, cfg.beam_max_width, 1, heads, kv_heads, dim, dtype, block)
    # Apply the same architecture/dtype/head support check as real decode.
    resolve_beam_decode_plan(
        base,
        prefix_lengths=(1,),
        suffix_length=1,
        fa_version=fa_version,
        fingerprint=fingerprint,
        mode="force_fused",
    )
    max_length = worker.model_config.max_model_len
    bound = -(-max_length // block) * block
    capacity = cfg.beam_max_decode_steps
    context = (bound, capacity, layout)
    cached = load_decode_calibration(fingerprint, fa_version, geometry, context=context)
    timings = {key: dict(points) for key, points in cached.timings.items()} if cached else {}
    schedule = cfg.deployment.beam_width
    batches = cfg.deployment.beam_batch_sizes
    changed = False
    with torch.cuda.device(cache.device), torch.inference_mode():
        stream = torch.cuda.Stream(device=cache.device)
        with torch.cuda.stream(stream):
            for suffix in range(1, min(3, capacity, len(schedule) if schedule else capacity)):
                width = schedule[suffix - 1] if schedule else cfg.beam_max_width
                limit = max_length - suffix
                for batch in batches:
                    if batch > worker.vllm_config.scheduler_config.max_num_seqs:
                        continue
                    key = (batch, width, suffix)
                    shape = replace(base, batch=batch, width=width)
                    points = timings.setdefault(key, {})
                    missing: dict[BeamDecodeConfig, list[int]] = {}
                    for length, config in _anchor_configs(shape, suffix, capability, limit).items():
                        previous = points.get(length)
                        if previous is not None and previous.config == config:
                            continue
                        missing.setdefault(config, []).append(length)
                        if previous is not None or length not in points:
                            # Failed or over-budget anchors must also break interpolation.
                            points[length] = None
                            changed = True
                    for config, lengths in missing.items():
                        try:
                            costs = _probe_curve(
                                cache, shape, suffix, context, fa_version, lengths, config
                            )
                        except Exception as error:  # noqa: BLE001 - native remains available.
                            logger.warning("Fused Beam decode probe skipped at %s (%s)", key, error)
                            continue
                        if costs:
                            points.update(costs)
                            changed = True
    if not changed:
        return cached
    result = BeamDecodeCalibration(fingerprint, fa_version, geometry, timings, context=context)
    try:
        store_decode_calibration(result)
    except OSError as error:
        logger.warning("Could not persist fused Beam decode calibration (%s)", error)
    return result


def ensure_beam_decode_calibration(worker: Any) -> BeamDecodeCalibration | None:
    """Install one device-local timing snapshot for this worker before capture."""
    if not hasattr(worker, "_gr_beam_decode_calibration"):
        try:
            calibration = _initialize(worker)
        except Exception as error:  # noqa: BLE001 - optional tuning cannot block startup.
            logger.warning("Skipping fused Beam decode calibration (%s)", error)
            calibration = None
        worker._gr_beam_decode_calibration = calibration
        host = getattr(worker, "vllm_config", None)
        if host is not None:
            host._gr_beam_decode_calibration = calibration
    return worker._gr_beam_decode_calibration
