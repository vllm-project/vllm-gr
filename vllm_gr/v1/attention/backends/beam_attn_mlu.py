# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Beam attention over a shared paged prefix and private suffix KV."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from vllm_mlu import _mlu_ops
from vllm_mlu.v1.attention.backends.tmo_flash_attn import (
    TMOFlashAttentionBackend,
    TMOFlashAttentionImpl,
    TMOFlashAttentionMetadataBuilder,
)
from vllm_mlu.v1.attention.backends.utils import MLUInferMode

from vllm_gr.platforms.mlu.profile import MLU_BEAM_STEPS

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from vllm.model_executor.layers.attention import Attention
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.kv_cache_interface import KVCacheSpec
    from vllm_mlu.v1.attention.backends.utils import MLUCommonAttentionMetadata

_MAX_SUFFIX_LENGTH = MLU_BEAM_STEPS - 1
_PRIVATE_PAGES_PER_BEAM = 2


@dataclass
class _LayerKV:
    paged_key: torch.Tensor
    paged_value: torch.Tensor
    suffix: torch.Tensor


@dataclass(frozen=True)
class _DecodeContext:
    layers: Mapping[str, _LayerKV]
    block_ids: torch.Tensor
    block_tables: torch.Tensor
    prompt_length: int
    active_rows: torch.Tensor
    suffix_length: int
    query_offsets: torch.Tensor
    kv_offsets: torch.Tensor
    workspace: torch.Tensor
    tail: torch.Tensor


@dataclass(frozen=True)
class _PagedLayerKV:
    key_cache: torch.Tensor
    value_cache: torch.Tensor
    private: torch.Tensor


@dataclass(frozen=True)
class _PagedDecodeContext:
    layers: Mapping[str, _PagedLayerKV]
    block_tables: torch.Tensor
    active_rows: torch.Tensor
    query_offsets: torch.Tensor
    kv_offsets: torch.Tensor
    kv_length: int
    private_page: int
    private_offset: int


_ACTIVE_DECODE: ContextVar[_DecodeContext | _PagedDecodeContext | None] = ContextVar(
    "mlu_gr_decode", default=None
)


_GR_PREFILL = ContextVar("mlu_gr_prefill", default=False)


@contextmanager
def mlu_beam_prefill() -> Iterator[None]:
    """Identify the GR stage-zero call to the native model runner."""
    token = _GR_PREFILL.set(True)
    try:
        yield
    finally:
        _GR_PREFILL.reset(token)


@contextmanager
def _activate_decode(context: _DecodeContext | _PagedDecodeContext) -> Iterator[None]:
    if _ACTIVE_DECODE.get() is not None:
        raise RuntimeError("MLU Beam attention does not support nested Decode forwards")
    token = _ACTIVE_DECODE.set(context)
    try:
        yield
    finally:
        _ACTIVE_DECODE.reset(token)


def _native_prefix_caches(
    layers: Mapping[str, Attention], width: int
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    if not layers or width < 1:
        raise ValueError("MLU Beam KV requires attention layers and a positive width")
    caches = {}
    for name, layer in layers.items():
        impl = layer.impl
        if not isinstance(impl, MLUBeamAttentionImpl):
            raise RuntimeError(f"MLU Beam attention was not selected for layer {name}")  # noqa: TRY004
        caches[name] = impl.get_beam_prefix_cache(layer)
    first_key = next(iter(caches.values()))[0]
    if any(
        key.device != first_key.device or key.shape[1:] != first_key.shape[1:]
        for key, _ in caches.values()
    ):
        raise ValueError("MLU Beam attention layers must share the device and KV geometry")
    return caches


def _check_active_rows(active_rows: torch.Tensor, width: int, device: torch.device) -> None:
    if (
        active_rows.shape != (width,)
        or active_rows.device != device
        or active_rows.dtype != torch.bool
    ):
        raise ValueError("MLU Beam attention requires a device bool mask for its physical rows")


def _check_prompt_blocks(
    block_ids: torch.Tensor, prompt_length: int, block_size: int, device: torch.device
) -> int:
    num_blocks = (prompt_length + block_size - 1) // block_size
    if (
        prompt_length < 1
        or block_ids.ndim != 1
        or block_ids.device != device
        or block_ids.dtype != torch.int32
        or block_ids.numel() < num_blocks
    ):
        raise ValueError("MLU Beam attention requires the device int32 prompt block IDs")
    return num_blocks


def _safe_parents(
    parent_indices: torch.Tensor, active_rows: torch.Tensor, width: int, device: torch.device
) -> torch.Tensor:
    _check_active_rows(active_rows, width, device)
    if (
        parent_indices.shape != (width,)
        or parent_indices.device != device
        or parent_indices.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("MLU Beam attention requires device integer parent indices")
    return torch.where(active_rows, parent_indices, 0)


class MLUBeamKVPool:
    """One eager Beam group's private KV across all native attention layers."""

    @staticmethod
    def estimate_device_bytes(
        num_layers: int,
        width: int,
        kv_heads: int,
        head_size: int,
        dtype: torch.dtype,
        *,
        block_size: int,
        max_prompt_length: int,
    ) -> int:
        """Include the private KV, reorder buffer, and one reusable layer workspace."""
        suffix_bytes = num_layers * 2 * width * _MAX_SUFFIX_LENGTH * kv_heads * head_size
        pages = max_prompt_length // block_size + width * _PRIVATE_PAGES_PER_BEAM
        scratch_bytes = 2 * (pages + 1) * kv_heads * block_size * head_size
        offsets_bytes = (width + 1 + pages) * torch.int32.itemsize
        return (2 * suffix_bytes + scratch_bytes) * dtype.itemsize + offsets_bytes

    def __init__(
        self, layers: Mapping[str, Attention], width: int, *, max_prompt_length: int
    ) -> None:
        self._width = width
        self._max_prompt_length = max_prompt_length
        caches = _native_prefix_caches(layers, width)
        first_key = next(iter(caches.values()))[0]
        self._device = first_key.device
        _, kv_heads, self._block_size, head_size = first_key.shape
        # One allocation per pool lets one gather and one clear cover all layers.
        self._suffix = first_key.new_zeros(
            (len(caches), 2, width, _MAX_SUFFIX_LENGTH, kv_heads, head_size)
        )
        self._reorder_buffer = torch.empty_like(self._suffix)
        prefix_pages = max_prompt_length // self._block_size
        private_pages = width * _PRIVATE_PAGES_PER_BEAM
        pages = prefix_pages + private_pages
        # Reuse this staging buffer across layers. The last page is a temporary
        # source for broadcasting the partial prompt page to the private tails.
        self._workspace = first_key.new_empty((2, pages + 1, kv_heads, self._block_size, head_size))
        self._tail = self._workspace[:, prefix_pages:pages].unflatten(
            1, (width, _PRIVATE_PAGES_PER_BEAM)
        )
        self._prefix_page_ids = torch.arange(prefix_pages, dtype=torch.int32, device=self._device)
        self._private_page_ids = torch.arange(
            prefix_pages, pages, dtype=torch.int32, device=self._device
        ).view(width, _PRIVATE_PAGES_PER_BEAM)
        self._layers = {
            name: _LayerKV(paged_key, paged_value, suffix)
            for (name, (paged_key, paged_value)), suffix in zip(
                caches.items(), self._suffix.unbind(0), strict=True
            )
        }
        self._query_offsets = torch.arange(width + 1, dtype=torch.int32, device=self._device)

    @property
    def device_bytes(self) -> int:
        """Persistent device bytes owned by the pool, excluding native KV."""
        return sum(
            tensor.nbytes
            for tensor in (
                self._query_offsets,
                self._suffix,
                self._reorder_buffer,
                self._workspace,
                self._prefix_page_ids,
                self._private_page_ids,
            )
        )

    def decode(
        self,
        block_ids: torch.Tensor,
        prompt_length: int,
        active_rows: torch.Tensor,
        suffix_length: int,
    ) -> AbstractContextManager[None]:
        """Route one synchronous eager model forward through private suffix attention."""
        _check_active_rows(active_rows, self._width, self._device)
        if not 1 <= prompt_length <= self._max_prompt_length or not (
            1 <= suffix_length <= _MAX_SUFFIX_LENGTH
        ):
            raise ValueError(
                "MLU Beam attention requires a prompt within capacity and one or two suffix tokens"
            )
        num_prompt_blocks = _check_prompt_blocks(
            block_ids, prompt_length, self._block_size, self._device
        )
        full_pages, partial_tokens = divmod(prompt_length, self._block_size)
        tail_pages = (partial_tokens + suffix_length + self._block_size - 1) // self._block_size
        block_tables = torch.cat(
            (
                self._prefix_page_ids[:full_pages].expand(self._width, -1),
                self._private_page_ids[:, :tail_pages],
            ),
            dim=1,
        )
        return _activate_decode(
            _DecodeContext(
                self._layers,
                block_ids[:num_prompt_blocks].long(),
                block_tables,
                prompt_length,
                active_rows,
                suffix_length,
                self._query_offsets,
                self._query_offsets * (prompt_length + suffix_length),
                self._workspace,
                self._tail,
            )
        )

    def reorder(self, parent_indices: torch.Tensor, active_rows: torch.Tensor) -> None:
        """Gather private KV from selected parents before writing the next token."""
        safe_parents = _safe_parents(parent_indices, active_rows, self._width, self._device)
        inactive = ~active_rows[None, None, :, None, None, None]
        torch.index_select(self._suffix, 2, safe_parents, out=self._reorder_buffer)
        self._reorder_buffer.masked_fill_(inactive, 0)
        self._suffix.copy_(self._reorder_buffer)

    def reset(self) -> None:
        """Clear the suffix at a request boundary."""
        self._suffix.zero_()


class MLUPagedBeamKVPool:
    """One native-format KV workspace for paged Beam Decode.

    A complete prompt page occupies one workspace page shared by all beams.
    Each beam owns two consecutive tail pages in the same address space.
    """

    @staticmethod
    def estimate_device_bytes(
        specs: Mapping[str, KVCacheSpec], width: int, max_prompt_length: int
    ) -> int:
        """Reserve workspace from the native KV budget before allocating either cache."""
        block_size = next(iter(specs.values())).block_size
        prefix_pages = max_prompt_length // block_size
        tail_pages = width * _PRIVATE_PAGES_PER_BEAM
        # Include one scratch copy of every tail page for duplicate-safe gather.
        layers = (prefix_pages + 2 * tail_pages) * sum(
            spec.page_size_bytes for spec in specs.values()
        )
        metadata = (width + 1 + prefix_pages + tail_pages) * torch.int32.itemsize
        return layers + metadata

    def __init__(
        self, layers: Mapping[str, Attention], width: int, *, max_prompt_length: int
    ) -> None:
        if max_prompt_length < 1:
            raise ValueError("MLU paged Beam KV requires a positive prompt capacity")
        self._width = width
        self._max_prompt_length = max_prompt_length
        self._prompt_length: int | None = None
        self._native_caches = _native_prefix_caches(layers, width)
        first_key = next(iter(self._native_caches.values()))[0]
        self._device = first_key.device
        _, kv_heads, self._block_size, head_size = first_key.shape
        prefix_pages = max_prompt_length // self._block_size
        private_pages = width * _PRIVATE_PAGES_PER_BEAM
        self._pages = first_key.new_empty(
            (
                len(layers),
                2,
                prefix_pages + private_pages,
                kv_heads,
                self._block_size,
                head_size,
            )
        )
        self._tail = self._pages[:, :, prefix_pages:].unflatten(2, (width, _PRIVATE_PAGES_PER_BEAM))
        self._tail.zero_()
        self._reorder_buffer = torch.empty_like(self._tail, memory_format=torch.contiguous_format)
        self._layers = {
            name: _PagedLayerKV(pages[0], pages[1], tail)
            for name, pages, tail in zip(
                layers, self._pages.unbind(0), self._tail.unbind(0), strict=True
            )
        }
        self._query_offsets = torch.arange(width + 1, dtype=torch.int32, device=self._device)
        self._prefix_page_ids = torch.arange(prefix_pages, dtype=torch.int32, device=self._device)
        self._private_page_ids = torch.arange(
            prefix_pages, prefix_pages + private_pages, dtype=torch.int32, device=self._device
        ).view(width, _PRIVATE_PAGES_PER_BEAM)

    @property
    def device_bytes(self) -> int:
        """Persistent workspace bytes, including the shared copy of the prefix."""
        return sum(
            tensor.nbytes
            for tensor in (
                self._pages,
                self._reorder_buffer,
                self._query_offsets,
                self._prefix_page_ids,
                self._private_page_ids,
            )
        )

    def prepare_prompt(self, block_ids: torch.Tensor, prompt_length: int) -> None:
        if self._prompt_length is not None:
            raise RuntimeError("MLU paged Beam KV still owns the previous prompt")
        if prompt_length > self._max_prompt_length:
            raise ValueError("MLU paged Beam prompt exceeds the allocated workspace")
        num_blocks = _check_prompt_blocks(block_ids, prompt_length, self._block_size, self._device)
        full_pages, partial_tokens = divmod(prompt_length, self._block_size)
        source_pages = block_ids[:num_blocks].long()
        for name, (key, value) in self._native_caches.items():
            layer = self._layers[name]
            for index, (source, shared) in enumerate(
                ((key, layer.key_cache), (value, layer.value_cache))
            ):
                if full_pages:
                    torch.index_select(
                        source, 0, source_pages[:full_pages], out=shared[:full_pages]
                    )
                if partial_tokens:
                    partial = source.index_select(0, source_pages[full_pages:])[
                        0, :, :partial_tokens
                    ]
                    layer.private[index, :, 0, :, :partial_tokens].copy_(partial)
        self._prompt_length = prompt_length

    def decode(
        self,
        block_ids: torch.Tensor,
        prompt_length: int,
        active_rows: torch.Tensor,
        suffix_length: int,
    ) -> AbstractContextManager[None]:
        _check_active_rows(active_rows, self._width, self._device)
        if self._prompt_length != prompt_length:
            raise RuntimeError("MLU paged Beam Decode requires an initialized prompt")
        if not 1 <= suffix_length <= _MAX_SUFFIX_LENGTH:
            raise ValueError("MLU paged Beam Decode requires one or two suffix tokens")
        full_pages, partial_tokens = divmod(prompt_length, self._block_size)
        private_page, private_offset = divmod(partial_tokens + suffix_length - 1, self._block_size)
        block_tables = torch.cat(
            (
                self._prefix_page_ids[:full_pages].expand(self._width, -1),
                self._private_page_ids[:, : private_page + 1],
            ),
            dim=1,
        )
        kv_length = prompt_length + suffix_length
        return _activate_decode(
            _PagedDecodeContext(
                self._layers,
                block_tables,
                active_rows,
                self._query_offsets,
                self._query_offsets * kv_length,
                kv_length,
                private_page,
                private_offset,
            )
        )

    def reorder(self, parent_indices: torch.Tensor, active_rows: torch.Tensor) -> None:
        safe_parents = _safe_parents(parent_indices, active_rows, self._width, self._device)
        # The gather snapshots all parents before writing any destination page.
        torch.index_select(self._tail, 2, safe_parents, out=self._reorder_buffer)
        self._reorder_buffer.masked_fill_(~active_rows[None, None, :, None, None, None, None], 0)
        self._tail.copy_(self._reorder_buffer)

    def reset(self) -> None:
        self._tail.zero_()
        self._prompt_length = None


def _stage_split_cache(layer: _LayerKV, decode: _DecodeContext) -> None:
    block_size = layer.paged_key.shape[2]
    full_pages, partial_tokens = divmod(decode.prompt_length, block_size)
    for source, suffix, workspace, tail in zip(
        (layer.paged_key, layer.paged_value),
        layer.suffix,
        decode.workspace,
        decode.tail,
        strict=True,
    ):
        if full_pages:
            torch.index_select(source, 0, decode.block_ids[:full_pages], out=workspace[:full_pages])
        if partial_tokens:
            partial_page = workspace[-1:]
            torch.index_select(source, 0, decode.block_ids[full_pages:], out=partial_page)
            tail[:, 0, :, :partial_tokens].copy_(partial_page[0, :, :partial_tokens])
        for index in range(decode.suffix_length):
            page, offset = divmod(partial_tokens + index, block_size)
            tail[:, page, :, offset].copy_(suffix[:, index])


class MLUBeamAttentionMetadataBuilder(TMOFlashAttentionMetadataBuilder):
    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: MLUCommonAttentionMetadata,
        fast_build: bool = False,
    ):
        meta = common_attn_metadata
        if (
            _GR_PREFILL.get()
            and meta.infer_mode is MLUInferMode.DECODE_ONLY
            and meta.num_reqs == meta.num_actual_tokens == meta.max_query_len == 1
            and meta.max_seq_len > 1
        ):
            # The one uncached final prompt query can see every existing key.
            # Keep the native KV write, but use paged Prefill FlashAttention and
            # avoid the separately rounded single-token QK norm/RoPE/KV fusion.
            meta = replace(meta, infer_mode=MLUInferMode.PREFILL_ONLY, causal=False)
        return super().build(common_prefix_len, meta, fast_build)


class MLUBeamAttentionBackend(TMOFlashAttentionBackend):
    """Retain the native KV layout, prefill backend, and metadata builder."""

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability | None) -> bool:
        # MLU580 exposes Cambricon capability 6.0 for the TMO kernels.
        return capability is not None and (capability.major, capability.minor) == (6, 0)

    @staticmethod
    def get_builder_cls() -> type[MLUBeamAttentionMetadataBuilder]:
        return MLUBeamAttentionMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[MLUBeamAttentionImpl]:
        return MLUBeamAttentionImpl


class MLUBeamAttentionImpl(TMOFlashAttentionImpl):
    def get_beam_prefix_cache(self, layer: Attention) -> tuple[torch.Tensor, torch.Tensor]:
        cache = layer.kv_cache
        if (
            self.attn_type != "decoder"
            or self.is_mla
            or self.sliding_window != (-1, -1)
            or self.alibi_slopes is not None
            or self.sinks is not None
            or self.logits_soft_cap != 0
            or self.kv_sharing_target_layer_name is not None
            or cache.ndim != 4
            or cache.dtype != torch.bfloat16
            or cache.device.type != "mlu"
        ):
            raise ValueError(
                f"Unsupported MLU Beam attention geometry for layer {layer.layer_name}"
            )
        key, value, key_scale, value_scale = self._get_kv_cache(cache, layer, False)
        if (
            key_scale is not None
            or value_scale is not None
            or key.shape != value.shape
            or key.shape[1] != self.num_kv_heads
            or key.shape[-1] != self.head_size
            or key.shape[2] < 1
        ):
            raise ValueError(f"Expected unquantized native LBHNC KV for layer {layer.layer_name}")
        return key, value

    def _attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        query_offsets: torch.Tensor,
        kv_offsets: torch.Tensor,
        kv_length: int,
        block_tables: torch.Tensor | None = None,
    ) -> torch.Tensor:
        result = _mlu_ops.flash_attention(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seq_lens_q=query_offsets,
            cu_seq_lens_kv=kv_offsets,
            alibi_slope=None,
            attn_bias=None,
            max_seq_len_q=1,
            max_seq_len_kv=kv_length,
            softmax_scale=self.scale,
            is_causal=False,
            compute_dtype=torch.float32,
            return_lse=False,
            block_tables=block_tables,
        )
        # The pinned binding returns a bare Tensor with LSE disabled.
        return result if isinstance(result, torch.Tensor) else result[0]

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output=None,
        output_scale=None,
        output_block_scale=None,
        kwargs=None,
    ):
        decode = _ACTIVE_DECODE.get()
        if decode is None:
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output=output,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
                kwargs=kwargs if kwargs is not None else {},
            )
        layer_kv = decode.layers.get(layer.layer_name)
        if layer_kv is None:
            raise RuntimeError(f"No MLU Beam KV allocated for layer {layer.layer_name}")
        width = decode.active_rows.numel()
        if (
            output is None
            or output_scale is not None
            or output_block_scale is not None
            or query.shape != (width, self.num_heads, self.head_size)
            or output.shape != query.shape
            or query.dtype != torch.bfloat16
            or key is None
            or value is None
            or key.shape != value.shape
            or key.shape != (width, self.num_kv_heads, self.head_size)
        ):
            raise RuntimeError("Unexpected MLU Beam Decode attention inputs")

        query = query.contiguous()
        active = decode.active_rows[:, None, None]
        if isinstance(decode, _PagedDecodeContext):
            paged = decode.layers[layer.layer_name]
            key_slot, value_slot = paged.private[
                :, :, decode.private_page, :, decode.private_offset
            ].unbind(0)
            key_slot.copy_(torch.where(active, key, key_slot))
            value_slot.copy_(torch.where(active, value, value_slot))
            result = self._attend(
                query,
                paged.key_cache,
                paged.value_cache,
                output,
                decode.query_offsets,
                decode.kv_offsets,
                decode.kv_length,
                decode.block_tables,
            )
            return result.masked_fill_(~active, 0)

        layer_kv = decode.layers[layer.layer_name]
        suffix = layer_kv.suffix
        key_slot, value_slot = suffix[:, :, decode.suffix_length - 1].unbind(0)
        key_slot.copy_(torch.where(active, key, key_slot))
        value_slot.copy_(torch.where(active, value, value_slot))
        # A single softmax avoids merging separately rounded BF16 outputs. The
        # current layer stages each full prompt page once, regardless of width.
        _stage_split_cache(layer_kv, decode)
        staged_key, staged_value = decode.workspace.unbind(0)
        result = self._attend(
            query,
            staged_key,
            staged_value,
            output,
            decode.query_offsets,
            decode.kv_offsets,
            decode.prompt_length + decode.suffix_length,
            decode.block_tables,
        )
        return result.masked_fill_(~active, 0)
