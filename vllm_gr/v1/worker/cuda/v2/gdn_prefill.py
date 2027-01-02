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

_FULL_PREFILL_BACKENDS = frozenset({"flashinfer", "triton"})
_TRITON_GDN_PREFILL_FULL_MAX_TOKENS = 2048


def _capture_rows(
    candidates: dict[CUDAGraphMode, list[BatchExecutionDescriptor]], limit: int
) -> int:
    # PW descriptors are keyed only by tokens, so the dummy batch can be
    # larger than the largest FULL request count in the GR grid.
    return max((d.dummy_num_reqs(limit) for ds in candidates.values() for d in ds), default=0)


def _state_groups(mapping: BeamKVCacheMapping) -> tuple[int, ...]:
    """The validated Beam mapping has one FA group and only GDN groups otherwise."""
    return tuple(i for i in range(len(mapping.groups)) if i != mapping.full_attention_group_id)


def _gdn_layers(runner: Any) -> list[Any]:
    mapping = runner._gr_beam_kv_cache_mapping
    layers = runner.compilation_config.static_forward_context
    return [
        layers[e.layer_name]
        for e in mapping.layers
        if e.kv_cache_group_id != mapping.full_attention_group_id
    ]


def _layer_prefill_backend(layer: Any) -> str | None:
    backend = getattr(layer, "gdn_prefill_backend", None)
    return None if backend is None else str(backend)


@dataclass(frozen=True)
class GDNBackendCapabilities:
    """Resolved GDN prefill backend policy shared across plan filtering and capture."""

    backend: str | None
    allow_full_padding: bool
    needs_flashinfer_cp_filter: bool
    uses_triton_chunks: bool


def resolve_backend_capabilities(runner: Any) -> GDNBackendCapabilities:
    """Resolve GDN prefill backend capabilities once when building the capture plan."""
    from vllm.platforms import current_platform

    gdn = _gdn_layers(runner)
    backends = {_layer_prefill_backend(layer) for layer in gdn}
    if len(backends) > 1:
        resolved = ", ".join(sorted(str(b) for b in backends))
        raise ValueError(
            f"Mixed GDN prefill backends are unsupported for CUDA graph capture: {resolved}"
        )
    backend = next(iter(backends), None)
    if backend == "triton":
        # Triton/FLA chunk kernels mask Q/K/V/g loads and output stores by
        # o_t < eos - bos and restrict recurrent-state updates to live chunks
        # via chunk_offsets, so padded tokens cannot affect live outputs or
        # recurrent state even on SM90.
        return GDNBackendCapabilities(
            backend="triton",
            allow_full_padding=True,
            needs_flashinfer_cp_filter=False,
            uses_triton_chunks=True,
        )
    # Fused convolution writes only live tokens. FlashInfer's SM90 kernel
    # reads the final K/V tile up to the tensor extent, so an uninitialized
    # padding row can contribute NaN even with a zero attention weight.
    allow_full_padding = not current_platform.is_device_capability(90)
    if backend == "flashinfer":
        return GDNBackendCapabilities(
            backend="flashinfer",
            allow_full_padding=allow_full_padding,
            needs_flashinfer_cp_filter=True,
            uses_triton_chunks=False,
        )
    return GDNBackendCapabilities(
        backend=backend,
        allow_full_padding=allow_full_padding,
        needs_flashinfer_cp_filter=False,
        uses_triton_chunks=False,
    )


def _max_chunk_count(num_reqs: int, num_tokens: int, chunk_size: int) -> int:
    """Tight upper bound on sum_i ceil(L_i / chunk_size) for L_i >= 1 summing to <= num_tokens."""
    if num_reqs <= 0 or num_tokens <= 0:
        return 0
    return num_reqs + max(num_tokens - num_reqs, 0) // chunk_size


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
    # With prefix caching, native code reads the column of the last block.
    for offset, group in enumerate(groups):
        tables[group][: batch.num_reqs].copy_((first + offset)[:, None])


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
    """Fused convolution with FlashInfer or Triton/FLA consumes dynamic GPU boundaries."""
    from vllm import envs
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import (
        gdn_prefill_conv_supported,
    )

    if (
        _layer_prefill_backend(layer) not in _FULL_PREFILL_BACKENDS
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


def filter_captures(
    runner: Any,
    candidates: dict[CUDAGraphMode, list[BatchExecutionDescriptor]],
    breakable: bool,
    capabilities: GDNBackendCapabilities | None = None,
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
    if capabilities is None:
        capabilities = resolve_backend_capabilities(runner)
    gdn = _gdn_layers(runner)
    if capabilities.backend not in _FULL_PREFILL_BACKENDS or not all(
        _supports_full(layer) for layer in gdn
    ):
        logger.info(
            "Skipping GDN FULL Prefill capture without fused convolution "
            "and a supported GDN prefill backend"
        )
        return
    if capabilities.needs_flashinfer_cp_filter:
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
    elif capabilities.uses_triton_chunks and CUDAGraphMode.PIECEWISE in candidates:
        # Above 2048 tokens Triton/FLA Prefill is compute-bound, so Breakable
        # PIECEWISE already matches FULL latency while avoiding large-bucket
        # capture time and graph memory on wide grids.
        kept = [desc for desc in full if desc.num_tokens <= _TRITON_GDN_PREFILL_FULL_MAX_TOKENS]
    else:
        kept = full
    if kept:
        candidates[CUDAGraphMode.FULL] = kept


class _TritonChunkStager:
    """Fixed-address Triton/FLA chunk buffers with no back-reference to capture state."""

    def __init__(
        self, max_chunks: int, max_reqs: int, chunk_size: int, device: torch.device
    ) -> None:
        from vllm.utils.torch_utils import PIN_MEMORY

        self.chunk_size = chunk_size
        self.chunk_indices = torch.empty((max_chunks, 2), dtype=torch.int32, device=device)
        self.chunk_offsets = torch.empty((max_reqs + 1,), dtype=torch.int64, device=device)
        # Precompute read-only B=1 templates so single-request replays (both exact
        # and padded buckets) avoid per-step NumPy and pinned-host allocations
        # while remaining async-DMA safe.
        pin = device.type == "cuda" and PIN_MEMORY
        self._b1_indices = torch.zeros((max_chunks, 2), dtype=torch.int32, pin_memory=pin)
        self._b1_indices[:, 1] = torch.arange(max_chunks, dtype=torch.int32)
        self._b1_offsets = torch.zeros((max_chunks + 1, 2), dtype=torch.int64, pin_memory=pin)
        self._b1_offsets[:, 1] = torch.arange(max_chunks + 1, dtype=torch.int64)

    def stage(
        self,
        query_start_loc_cpu: np.ndarray | torch.Tensor,
        num_reqs: int,
        num_tokens_after_padding: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage FLA chunk indices/offsets into fixed-address buffers for FULL replay."""
        from vllm.utils.torch_utils import async_tensor_h2d

        cu = (
            query_start_loc_cpu[: num_reqs + 1].numpy()
            if isinstance(query_start_loc_cpu, torch.Tensor)
            else query_start_loc_cpu[: num_reqs + 1]
        )
        nt_cap = _max_chunk_count(num_reqs, num_tokens_after_padding, self.chunk_size)
        chunk_indices = self.chunk_indices[:nt_cap]
        chunk_offsets = self.chunk_offsets[: num_reqs + 1]
        non_blocking = chunk_indices.device.type != "cpu"

        if num_reqs == 1:
            length = int(cu[1]) - int(cu[0])
            nt_live = (length + self.chunk_size - 1) // self.chunk_size if length > 0 else 0
            if nt_live > nt_cap:
                raise ValueError(
                    f"GDN chunk count {nt_live} exceeds captured capacity {nt_cap} "
                    f"for {num_reqs} requests in {num_tokens_after_padding} tokens"
                )
            # For B=1 every trailing slot i >= nt_live has i * chunk_size >= length.
            # chunk_fwd_kernel_o can still load an unwritten in-bounds state tile for
            # a trailing CTA, but o_t < eos - bos masks all Q/K/V/g loads and output
            # stores while chunk_offsets=[0, nt_live] restricts recurrent-state updates
            # to live chunks, so padded chunks cannot affect live outputs or state.
            chunk_indices.copy_(self._b1_indices[:nt_cap], non_blocking=non_blocking)
            chunk_offsets.copy_(self._b1_offsets[nt_live], non_blocking=non_blocking)
            return chunk_indices, chunk_offsets

        lens = np.diff(cu)
        counts = (lens + (self.chunk_size - 1)) // self.chunk_size
        nt_live = int(counts.sum())
        if nt_live > nt_cap:
            raise ValueError(
                f"GDN chunk count {nt_live} exceeds captured capacity {nt_cap} "
                f"for {num_reqs} requests in {num_tokens_after_padding} tokens"
            )

        offsets_np: np.ndarray[Any, Any] = np.empty(num_reqs + 1, dtype=np.int64)
        offsets_np[0] = 0
        np.cumsum(counts, out=offsets_np[1:])

        # Pad trailing chunk slots with an out-of-range chunk index on row 0.
        # chunk_fwd_kernel_o can still load an unwritten in-bounds state tile
        # for a sentinel CTA, but o_t < eos - bos masks all Q/K/V/g loads and
        # output stores and chunk_offsets bounds recurrent-state updates to live
        # chunks, so padded chunks cannot affect live outputs or recurrent state.
        sentinel_chunk = (num_tokens_after_padding + self.chunk_size - 1) // self.chunk_size
        indices_np: np.ndarray[Any, Any] = np.empty((nt_cap, 2), dtype=np.int32)
        if nt_live > 0:
            seq_ids: np.ndarray[Any, Any] = np.repeat(np.arange(num_reqs, dtype=np.int32), counts)
            starts: np.ndarray[Any, Any] = np.repeat(
                offsets_np[:-1].astype(np.int32, copy=False), counts
            )
            local_ids = np.arange(nt_live, dtype=np.int32) - starts
            indices_np[:nt_live, 0] = seq_ids
            indices_np[:nt_live, 1] = local_ids
        if nt_live < nt_cap:
            indices_np[nt_live:, 0] = 0
            indices_np[nt_live:, 1] = sentinel_chunk

        if not non_blocking:
            chunk_indices.copy_(torch.from_numpy(indices_np))
            chunk_offsets.copy_(torch.from_numpy(offsets_np))
        else:
            async_tensor_h2d(indices_np, out=chunk_indices)
            async_tensor_h2d(offsets_np, out=chunk_offsets)
        return chunk_indices, chunk_offsets


@dataclass
class _PrefillGroup:
    """Override just the GDN group's decode-only FULL builder entry point."""

    group: Any
    initial_state: torch.Tensor
    chunk_stager: _TritonChunkStager | None = None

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
        if self.chunk_stager is not None:
            if metadata.chunk_indices is None or metadata.chunk_offsets is None:
                raise ValueError("Triton GDN FULL graphs require FLA chunk metadata")
            metadata.chunk_indices, metadata.chunk_offsets = self.chunk_stager.stage(
                common.query_start_loc_cpu,
                common.num_reqs,
                common.num_actual_tokens,
            )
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
        capabilities = manager._gdn_capabilities
        if capabilities is None:
            capabilities = resolve_backend_capabilities(runner)
        full_descs = [
            d for d in manager._capture_descs.get(CUDAGraphMode.FULL, []) if d.num_reqs is not None
        ]
        self.chunk_stager: _TritonChunkStager | None = None
        if full_descs and capabilities.uses_triton_chunks:
            from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

            max_chunks = max(
                _max_chunk_count(d.num_reqs, d.num_tokens, FLA_CHUNK_SIZE)
                for d in full_descs
                if d.num_reqs is not None
            )
            max_full_rows = max(d.num_reqs for d in full_descs if d.num_reqs is not None)
            self.chunk_stager = _TritonChunkStager(
                max_chunks, max_full_rows, FLA_CHUNK_SIZE, runner.device
            )
        self.full_groups = [
            [_PrefillGroup(group, self.fresh, self.chunk_stager) for group in groups]
            if i in self.groups
            else groups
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

    @property
    def chunk_indices(self) -> torch.Tensor | None:
        return None if self.chunk_stager is None else self.chunk_stager.chunk_indices

    @property
    def chunk_offsets(self) -> torch.Tensor | None:
        return None if self.chunk_stager is None else self.chunk_stager.chunk_offsets

    def stage_chunk_metadata(
        self,
        query_start_loc_cpu: np.ndarray | torch.Tensor,
        num_reqs: int,
        num_tokens_after_padding: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage FLA chunk indices/offsets into fixed-address buffers for FULL replay."""
        if self.chunk_stager is None:
            raise RuntimeError("GDN chunk staging buffers are not allocated")
        return self.chunk_stager.stage(query_start_loc_cpu, num_reqs, num_tokens_after_padding)

    def prepare_full_replay_inputs(
        self,
        batch_desc: BatchExecutionDescriptor,
        input_batch: InputBatch,
    ) -> None:
        """Stage Triton/FLA chunk metadata when replaying a captured FULL graph."""
        if (
            self.chunk_stager is None
            or not input_batch.has_prefill
            or input_batch.num_reqs != input_batch.num_reqs_after_padding
        ):
            return
        self.chunk_stager.stage(
            input_batch.query_start_loc_np,
            input_batch.num_reqs,
            batch_desc.num_tokens,
        )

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
            # With prefix caching, native code reads the column of the last block.
            block_tables[group][:rows].copy_(self.slots[:rows, offset, None])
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
