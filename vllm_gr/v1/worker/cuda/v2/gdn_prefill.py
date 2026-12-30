# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GDN state for CUDA V2 startup and fresh-prompt Prefill captures."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.worker.extensible_kv_cache import (
    ensure_kv_cache_blocks,
    num_committable_kv_blocks,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_gr.v1.beam.kv_cache_mapping import BeamKVCacheMapping
    from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
        GRPrefillCudaGraphManager,
    )

logger = init_logger(__name__)


def _capture_rows(
    candidates: dict[CUDAGraphMode, list[BatchExecutionDescriptor]], limit: int
) -> int:
    # PW descriptors are keyed only by tokens, so the dummy batch can be
    # larger than the largest FULL request count in the GR grid.
    return max((d.dummy_num_reqs(limit) for ds in candidates.values() for d in ds), default=0)


def _state_groups(mapping: BeamKVCacheMapping) -> tuple[int, ...]:
    """The validated Beam mapping has one FA group and only GDN groups otherwise."""
    return tuple(i for i in range(len(mapping.groups)) if i != mapping.full_attention_group_id)


def _reserve_blocks(runner: Any, groups: int, rows: int) -> None:
    # KV groups share one block pool. Block zero is reserved, and unlike
    # attention's PAD_SLOT_ID it is a *write target* for the recurrent state.
    required = 1 + groups * rows
    limit = num_committable_kv_blocks(runner)
    if required > limit:
        raise ValueError(f"GDN warmup needs {required} KV blocks for {rows} rows, got {limit}")
    ensure_kv_cache_blocks(runner, required)
    cache = runner.extensible_kv_cache
    if cache is not None and cache.num_committed_blocks < required:
        raise RuntimeError("GDN warmup could not commit the required KV blocks")


def prepare_sizing_slots(runner: Any, batch: InputBatch, tables: tuple[torch.Tensor, ...]) -> None:
    """Keep a sizing request's state in the same slot as rows are reordered."""
    from vllm.utils.torch_utils import async_tensor_h2d

    groups = _state_groups(runner._gr_beam_kv_cache_mapping)
    # Native sizing appends Prefills to a Decode request and retires all
    # rows together. Request pool indices can be sparse and arbitrarily high.
    rows = {req: i for i, req in enumerate(runner.req_states.req_id_to_index)}
    _reserve_blocks(runner, len(groups), len(rows))
    first = async_tensor_h2d(
        [1 + rows[req] * len(groups) for req in batch.req_ids],
        dtype=torch.int32,
        device=runner.device,
    )
    for offset, group in enumerate(groups):
        tables[group][: batch.num_reqs, 0].copy_(first + offset)


def reserve_profile_slots(runner: Any, config: KVCacheConfig) -> None:
    """Size only the throwaway cache built by native graph memory profiling."""
    from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder

    from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import PrefillCapturePlan
    from vllm_gr.v1.worker.prefill_graph_common import is_prefill_graph_enabled

    if not is_prefill_graph_enabled(runner):
        return
    # No manager exists before KV initialization. The configured plan is
    # an upper bound on the candidates retained once the layers are bound.
    plan = PrefillCapturePlan.for_runner(runner, runner.compilation_config.cudagraph_mode)
    rows = _capture_rows(plan.descriptors(), plan.max_batch_size)
    required = 1 + (len(config.kv_cache_groups) - 1) * rows
    if required > config.num_blocks:
        builder = get_kv_cache_config_builder(runner.vllm_config)
        sized = builder.get_kv_cache_config_from_groups(
            runner.vllm_config, config.kv_cache_groups, num_blocks=required
        )
        # The caller also reads num_blocks after initialize_kv_cache returns.
        config.num_blocks = sized.num_blocks
        config.kv_cache_tensors = sized.kv_cache_tensors


def _supports_full(layer: Any) -> bool:
    """Only fused convolution and FlashInfer consume dynamic GPU boundaries."""
    from vllm import envs
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import (
        gdn_prefill_conv_supported,
    )

    if (
        layer.gdn_prefill_backend != "flashinfer"
        or layer.conv1d.bias is not None
        or layer.activation not in ("silu", "swish")
        or envs.VLLM_BATCH_INVARIANT
    ):
        return False
    state = layer.kv_cache[0]
    if not is_conv_state_dim_first():
        state = state.transpose(-1, -2)
    weight = layer.conv1d.weight.squeeze(1)
    # Qwen3.5 splits QKV from the left of the packed QKVZ projection.
    qkvz = weight.new_empty((1, weight.size(0) + layer.value_dim // layer.tp_size))
    return gdn_prefill_conv_supported(
        qkvz[:, : weight.size(0)], weight, state, layer.head_k_dim, layer.head_v_dim
    )


def supports_full_padding() -> bool:
    """Whether FlashInfer bounds K/V loads by the live sequence end."""
    from vllm.platforms import current_platform

    # Fused convolution writes only live tokens. FlashInfer's SM90 kernel
    # reads the final K/V tile up to the tensor extent, so an uninitialized
    # padding row can contribute NaN even with a zero attention weight.
    return not current_platform.is_device_capability(90)


def filter_captures(
    runner: Any,
    candidates: dict[CUDAGraphMode, list[BatchExecutionDescriptor]],
    breakable: bool,
) -> None:
    """Filter native capture capabilities without changing the dispatch grid."""
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        _FI_GDN_PREFILL_CP_MIN_TOKENS,
    )
    from vllm.platforms import current_platform

    if not breakable:
        candidates.pop(CUDAGraphMode.PIECEWISE, None)
    full = candidates.pop(CUDAGraphMode.FULL, [])
    if not full:
        return
    mapping = runner._gr_beam_kv_cache_mapping
    layers = runner.compilation_config.static_forward_context
    gdn = [
        layers[e.layer_name]
        for e in mapping.layers
        if e.kv_cache_group_id != mapping.full_attention_group_id
    ]
    if not all(_supports_full(layer) for layer in gdn):
        logger.info("Skipping GDN FULL Prefill capture without fused convolution and FlashInfer")
        return
    # CP reads and clears the destination instead of accepting separate
    # write indices. Preserve the non-CP path for every length in the bucket.
    heads = min(layer.num_v_heads // layer.tp_size for layer in gdn)
    units = current_platform.num_compute_units(runner.device.index)
    kept = [
        desc
        for desc in full
        if desc.num_tokens < _FI_GDN_PREFILL_CP_MIN_TOKENS
        or (desc.num_reqs is not None and desc.num_reqs * heads >= units)
    ]
    if kept:
        candidates[CUDAGraphMode.FULL] = kept


@dataclass
class _PrefillGroup:
    """Override just the GDN group's decode-only FULL builder entry point."""

    group: Any
    initial_state: torch.Tensor

    def __getattr__(self, name: str) -> Any:
        return getattr(self.group, name)

    def build_metadata_for_cudagraph_capture(self, common: Any, ubatch_idx: int = 0) -> Any:
        metadata = self.group.build_metadata(common, ubatch_idx)
        if metadata.num_prefills != common.num_reqs or metadata.checkpoint is not None:
            raise ValueError("GDN FULL graphs require a fresh prompt in every row")
        # build() computes this mask outside the graph. The FULL eligibility
        # check guarantees zero history. Keep one live mask across all graphs.
        fresh = self.initial_state[: common.num_reqs]
        metadata.has_initial_state = metadata.prefill_has_initial_state = fresh
        return metadata


class GDNCaptureState:
    """Capture state and the attention groups needed by fresh FULL replays."""

    def __init__(self, manager: GRPrefillCudaGraphManager) -> None:
        runner = manager.runner
        rows = _capture_rows(manager._capture_descs, manager.max_num_reqs)
        self.state = runner.model_state
        self.groups = _state_groups(runner._gr_beam_kv_cache_mapping)
        _reserve_blocks(runner, len(self.groups), rows)
        self.fresh = torch.zeros(rows, dtype=torch.bool, device=runner.device)
        self.slots = torch.arange(
            1, 1 + rows * len(self.groups), dtype=torch.int32, device=runner.device
        ).view(rows, -1)
        self.full_groups = [
            [_PrefillGroup(group, self.fresh) for group in groups] if i in self.groups else groups
            for i, groups in enumerate(runner.attn_groups)
        ]

        # A fresh FULL graph reads the real query boundaries, state block
        # tables and the persistent all-false history mask directly. Live GDN
        # metadata only feeds eager/PIECEWISE or auxiliary consumers. Keep
        # native full-attention builders, including their staging side effects.
        self.native_groups = runner.attn_groups
        self.replay_groups = [
            [] if i in self.groups else groups for i, groups in enumerate(self.native_groups)
        ]
        config = runner.vllm_config
        self.can_skip_gdn = (
            config.parallel_config.data_parallel_size == 1
            and config.parallel_config.pipeline_parallel_size == 1
            and getattr(config, "kv_transfer_config", None) is None
            and getattr(config, "speculative_config", None) is None
            and not getattr(self.state, "prefix_caching", False)
            and not getattr(self.state, "_use_replayssm_trackers", False)
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.state, name)

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[Any]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
    ) -> Any:
        # Native preparation clears the persistent tables before each warmup
        # and capture. Populate their GDN columns outside the recorded forward.
        rows = input_batch.num_reqs
        for offset, group in enumerate(self.groups):
            block_tables[group][:rows, 0].copy_(self.slots[:rows, offset])
        # Even a one-token fresh prompt must be classified as a Prefill.
        batch = replace(
            input_batch, is_prefilling_np=np.ones(rows, dtype=np.bool_), has_prefill=True
        )
        return self.state.prepare_attn(
            batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            self.full_groups if for_capture else attn_groups,
            kv_cache_config,
            for_capture=for_capture,
        )
