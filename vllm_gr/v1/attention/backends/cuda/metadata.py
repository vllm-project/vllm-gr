# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA metadata policy and persistent Decode metadata construction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from functools import lru_cache
from typing import Any

import torch
from vllm import envs

from vllm_gr.config import GRConfig
from vllm_gr.config.models import DEFAULT_DEPLOYMENT
from vllm_gr.v1.attention.backends.beam_attn_metadata import (
    BeamAttentionMetadata,
    BeamAttentionMetadataBuilder,
)
from vllm_gr.v1.attention.backends.beam_prefix_policy import configured_fa_version
from vllm_gr.v1.beam import BEAM_DATA_VAR


class A100BeamDecodeMode(IntEnum):
    NATIVE = 0
    WIDE = 1
    DEFERRED = 2


@lru_cache(maxsize=16)
def _is_a100_pcie_40gb(device_index: int) -> bool:
    props = torch.cuda.get_device_properties(device_index)
    return (props.major, props.minor, props.multi_processor_count) == (
        8,
        0,
        108,
    ) and props.name == "NVIDIA A100-PCIE-40GB"


def is_a100_beam_decode_shape(
    device: torch.device,
    dtype: torch.dtype,
    batch: int,
    width: int,
    heads: int,
    kv_heads: int,
    dim: int,
    page_size: int,
) -> bool:
    """The device and static geometry covered by the A100 FA2 comparison."""
    return (
        device.type == "cuda"
        and dtype == torch.bfloat16
        and batch in (1, 2, 4)
        and width in (128, 256)
        and (heads, kv_heads, dim, page_size) == (16, 8, 128, 16)
        and _is_a100_pcie_40gb(
            device.index if device.index is not None else torch.cuda.current_device()
        )
    )


def a100_beam_decode_mode(
    batch: int, width: int, prefix_lengths: Sequence[int], suffix_length: int
) -> A100BeamDecodeMode:
    """Select from the paired A100 runs using host request lengths and a one-based suffix length."""
    if batch < 1 or len(prefix_lengths) != batch or suffix_length not in (1, 2):
        return A100BeamDecodeMode.NATIVE
    if batch == 1 and width == 128:
        length = prefix_lengths[0]
        if length in (512, 1024) or (length in (256, 2048) and suffix_length == 1):
            return A100BeamDecodeMode.DEFERRED
        if length == 128 or (length == 256 and suffix_length == 2):
            return A100BeamDecodeMode.WIDE
    if (
        (batch, width) in ((1, 256), (2, 128))
        and suffix_length == 1
        and all(length == 128 for length in prefix_lengths)
    ):
        return A100BeamDecodeMode.WIDE
    return A100BeamDecodeMode.NATIVE


@dataclass
class CudaBeamAttentionMetadata(BeamAttentionMetadata):
    scheduler_metadata: dict | None = None
    prefix_scheduler_metadata: dict | None = None
    max_num_splits: int = 0
    prefix_length_bucket: int = 0
    prefix_policy: str = DEFAULT_DEPLOYMENT.prefix_policy
    prefix_min_chain_us: float = DEFAULT_DEPLOYMENT.prefix_min_chain_us
    prefix_calibrations: dict | None = None
    explicit_fa_version: int | None = None
    # Async Beam graphs key this mode. Other builders leave capture decisions to their owner.
    a100_beam_decode_mode: A100BeamDecodeMode | None = None


def _get_fp8_dtype_for_flashattn(kv_cache_dtype: str) -> torch.dtype:
    if kv_cache_dtype in ("fp8", "fp8_e4m3"):
        return torch.float8_e4m3fn
    raise ValueError(f"Unrecognized FP8 dtype: {kv_cache_dtype}")


def get_schedule(
    ctx: CudaBeamAttentionMetadataBuilder,
    *,
    batch_size: int,
    cu_query_lens: torch.Tensor,
    max_query_len: int,
    seqlens: torch.Tensor,
    max_seq_len: int,
    causal: bool,
    max_num_splits: int,
    scheduler: Callable[..., dict | None] | None,
) -> dict | None:
    if not ctx.aot_schedule:
        return None

    cache_dtype = getattr(getattr(ctx, "cache_config", None), "cache_dtype", "auto")
    if cache_dtype.startswith("fp8"):
        qkv_dtype = _get_fp8_dtype_for_flashattn(cache_dtype)
    else:
        qkv_dtype = ctx.kv_cache_dtype

    assert scheduler is not None
    return scheduler(
        batch_size=batch_size,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_seq_len,
        num_heads_q=ctx.num_heads_q,
        num_heads_kv=ctx.num_kv_heads,
        headdim=ctx.headdim,
        cache_seqlens=seqlens,
        qkv_dtype=qkv_dtype,
        cu_seqlens_q=cu_query_lens,
        page_size=ctx.block_size,
        causal=causal,
        window_size=ctx.aot_sliding_window,
        num_splits=max_num_splits,
    )


def get_scheduler_metadata(*args, **kwargs):
    from vllm.v1.attention.backends.fa_utils import is_flash_attn_varlen_func_available

    if not is_flash_attn_varlen_func_available():
        raise RuntimeError("BeamAttentionMetadataBuilder requires FlashAttention scheduler support")
    from vllm.v1.attention.backends.fa_utils import (
        get_scheduler_metadata as _get_scheduler_metadata,
    )

    return _get_scheduler_metadata(*args, **kwargs)


def build_async(
    *,
    layout: dict[str, list[int]],
    views: dict[str, torch.Tensor],
    session: Any,
    mask: torch.Tensor,
    slots: torch.Tensor,
    block_size: int,
    max_model_len: int,
    num_heads: int,
    num_kv_heads: int,
    prefix_policy: str = DEFAULT_DEPLOYMENT.prefix_policy,
    prefix_min_chain_us: float = DEFAULT_DEPLOYMENT.prefix_min_chain_us,
    prefix_calibrations: dict | None = None,
    explicit_fa_version: int | None = None,
) -> CudaBeamAttentionMetadata:
    """Build a fresh metadata description over stable device storage each step.

    Native execution uses block-aligned model/pool bounds. A matching
    measured profile enables bounded prefix-length graph buckets.
    """
    if session is None or not session.is_active:
        raise RuntimeError("Beam decode requires an active beam session and KV pool")
    rows = len(layout["positions"])
    batch = len(layout["prefix_lengths"])
    width = rows // batch
    blocks = views["blocks"].view(batch, -1)
    from vllm_gr.v1.attention.backends.beam_prefix_policy import (
        PrefixShape,
        available_prefix_versions,
        device_fingerprint,
        multi_processor_count,
        prefix_bucket,
        resolve_prefix_plan,
    )

    bucket = 0
    if not envs.VLLM_BATCH_INVARIANT and prefix_policy != "off":
        candidate = prefix_bucket(max(layout["prefix_lengths"]), block_size, max_model_len)
        versions = available_prefix_versions(blocks.device.index)
        explicit = explicit_fa_version
        plan = None
        if versions:
            plan = resolve_prefix_plan(
                PrefixShape(
                    batch=batch,
                    width=width,
                    length=candidate,
                    heads=num_heads,
                    kv_heads=num_kv_heads,
                    dim=session.context.pools[0].unshared_key.shape[-1],
                    dtype=str(session.context.dtype),
                    block_size=block_size,
                ),
                # An explicit choice decides the backend; otherwise the best
                # supported one (FA3/FA4) keeps its own split-K heuristic and
                # does not need a length-scoped graph bound.
                default_version=explicit if explicit is not None else max(versions),
                fingerprint=device_fingerprint(blocks.device.index),
                supported_versions=versions,
                sm_count=multi_processor_count(blocks.device.index),
                explicit_version=explicit,
                policy=prefix_policy,
                min_chain_us=prefix_min_chain_us,
                calibrations=prefix_calibrations,
            )
        if plan is not None and plan.segments > 1:
            pages = (candidate + block_size - 1) // block_size
            chunk = max(1, (pages + plan.segments - 1) // plan.segments)
            if chunk * plan.segments <= blocks.shape[1]:
                bucket = candidate
    mode = A100BeamDecodeMode.NATIVE
    if (
        not bucket
        and getattr(session.context, "enable_fused_beam_decode", False)
        and session.context.enable_short_suffix_attention
        and not envs.VLLM_BATCH_INVARIANT
        and explicit_fa_version in (None, 2)
        and is_a100_beam_decode_shape(
            blocks.device,
            session.context.dtype,
            batch,
            width,
            num_heads,
            num_kv_heads,
            session.context.pools[0].unshared_key.shape[-1],
            block_size,
        )
    ):
        # CPU preparation uses one decode step for the entire batch. Re-evaluate
        # on every dispatch before graph selection, without reading device values.
        mode = a100_beam_decode_mode(
            batch, width, layout["prefix_lengths"], layout["suffix_lengths"][0]
        )
    return CudaBeamAttentionMetadata(
        num_actual_tokens=rows,
        prefix_policy=prefix_policy,
        prefix_min_chain_us=prefix_min_chain_us,
        explicit_fa_version=explicit_fa_version,
        a100_beam_decode_mode=mode,
        prefix_calibrations=prefix_calibrations,
        num_reqs=batch,
        max_query_len=width,
        query_start_loc=views["query"],
        query_start_loc_cpu=list(layout["query"]),
        max_seq_len=max_model_len,
        seq_lens=views["sequence"],
        seq_lens_cpu=list(layout["sequence"]),
        block_table=blocks,
        slot_mapping=slots,
        is_beam_decode=True,
        beam_session=session,
        beam_active_mask=mask,
        prefix_indices=views["logits"],
        num_prefix_indices=rows,
        prefix_cu_seqlens_q_device=views["query"],
        prefix_seqlens_kv_device=views["prefix_lengths"],
        prefix_max_q_len=width,
        prefix_max_seq_len=bucket or ((max_model_len + block_size - 1) // block_size) * block_size,
        prefix_length_bucket=bucket,
        prefix_block_table=blocks,
        prefix_seqlens_q_cpu=[width] * batch,
        prefix_cu_seqlens_q_cpu=list(layout["query"]),
        prefix_seqlens_kv_cpu=list(layout["prefix_lengths"]),
        suffix_cu_seqlens_q_device=views["suffix_query"],
        suffix_cu_seqlens_k_device=views["suffix_offsets"],
        suffix_seqlens_kv_device=views["suffix_lengths"],
        suffix_max_q_len=1,
        suffix_max_seq_len=session.context.max_decode_steps,
        suffix_seqlens_q_cpu=[1] * rows,
        suffix_cu_seqlens_q_cpu=list(layout["suffix_query"]),
        suffix_seqlens_kv_cpu=list(layout["suffix_lengths"]),
        suffix_cu_seqlens_kv_cpu=list(layout["suffix_offsets"]),
        incremental_suffix_kv_len=layout["suffix_lengths"][0],
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
    )


class CudaBeamAttentionMetadataBuilder(BeamAttentionMetadataBuilder):
    fixed_buffer_metadata = True
    device_seqlens = True
    metadata_cls = CudaBeamAttentionMetadata

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.aot_schedule = False
        self.aot_sliding_window: tuple[int, int] | None = None
        self.max_num_splits = 0
        self.use_full_cuda_graph = self.compilation_config.cudagraph_mode.has_full_cudagraphs()
        self.max_cudagraph_size = self.compilation_config.max_cudagraph_capture_size

        if self.use_full_cuda_graph and self.aot_schedule:
            self.scheduler_metadata = torch.zeros(
                vllm_config.scheduler_config.max_num_seqs + 1,
                dtype=torch.int32,
                device=self.device,
            )
            if hasattr(vllm_config, "attention_config") and hasattr(
                vllm_config.attention_config, "flash_attn_max_num_splits_for_cuda_graph"
            ):
                self.max_num_splits = (
                    vllm_config.attention_config.flash_attn_max_num_splits_for_cuda_graph
                )

        self._v2_gr_prefill_capture = bool(
            vllm_config.use_v2_model_runner
            and GRConfig.from_vllm_config(vllm_config).beam_worker_decision
        )

    def _get_max_num_splits(self, num_actual_tokens: int) -> int:
        if envs.VLLM_BATCH_INVARIANT:
            return 1
        max_num_splits = 0
        if (
            self.use_full_cuda_graph
            and self.max_cudagraph_size is not None
            and num_actual_tokens <= self.max_cudagraph_size
        ):
            max_num_splits = self.max_num_splits

        return max_num_splits

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        self.aot_schedule = self.aot_schedule and not fast_build
        if self.aot_sliding_window is None:
            self.aot_sliding_window = (-1, -1)
        return super().build(common_prefix_len, common_attn_metadata, fast_build)

    def build_for_cudagraph_capture(self, common_attn_metadata):
        beam_info = BEAM_DATA_VAR.get()
        beam_data = beam_info.get("beam_data", {}) if beam_info else {}
        if getattr(self, "_v2_gr_prefill_capture", False) and not any(
            row and row.get("is_beam_decode", False) for row in beam_data.values()
        ):
            common_attn_metadata = replace(
                common_attn_metadata,
                max_query_len=min(
                    common_attn_metadata.num_actual_tokens, self.model_config.max_model_len
                ),
                max_seq_len=self.model_config.max_model_len,
            )
        return super().build_for_cudagraph_capture(common_attn_metadata)

    def _finalize_metadata(self, metadata, geom_key):
        metadata.max_num_splits = self._get_max_num_splits(metadata.num_actual_tokens)
        if not metadata.prefix_seqlens_q_cpu:
            return metadata
        schedule_cache = self._geometry_cache().setdefault("schedule", {})
        if geom_key is not None and geom_key in schedule_cache:
            metadata.prefix_scheduler_metadata = schedule_cache[geom_key]
        else:
            metadata.prefix_scheduler_metadata = get_schedule(
                self,
                batch_size=len(metadata.prefix_seqlens_q_cpu),
                cu_query_lens=metadata.prefix_cu_seqlens_q_device,
                max_query_len=metadata.prefix_max_q_len,
                seqlens=metadata.prefix_seqlens_kv_device,
                max_seq_len=metadata.prefix_max_seq_len,
                causal=False,
                max_num_splits=metadata.max_num_splits,
                scheduler=get_scheduler_metadata,
            )
            if geom_key is not None:
                schedule_cache[geom_key] = metadata.prefix_scheduler_metadata
        return metadata

    def _make_metadata(self, **kwargs) -> BeamAttentionMetadata:
        if kwargs.get("is_beam_decode"):
            deployment = GRConfig.from_vllm_config(self.vllm_config).deployment
            kwargs.update(
                explicit_fa_version=configured_fa_version(self.vllm_config),
                prefix_policy=deployment.prefix_policy,
                prefix_min_chain_us=deployment.prefix_min_chain_us,
                prefix_calibrations=getattr(self.vllm_config, "_gr_prefix_calibrations", None),
            )
        return super()._make_metadata(**kwargs)
