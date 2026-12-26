# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Beam attention over a shared paged prefix and private suffix KV."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm_mlu import _mlu_ops
from vllm_mlu.v1.attention.backends.tmo_flash_attn import (
    TMOFlashAttentionBackend,
    TMOFlashAttentionImpl,
)

from vllm_gr.platforms.mlu.profile import MLU_BEAM_STEPS

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from vllm.model_executor.layers.attention import Attention
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.kv_cache_interface import KVCacheSpec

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
    block_tables: torch.Tensor
    prompt_length: int
    active_rows: torch.Tensor
    suffix_length: int
    query_offsets: torch.Tensor
    prefix_offsets: torch.Tensor
    suffix_offsets: torch.Tensor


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
        num_layers: int, width: int, kv_heads: int, head_size: int, dtype: torch.dtype
    ) -> int:
        """Include the private keys, values, duplicate-safe reorder and offsets."""
        suffix_bytes = num_layers * 2 * width * _MAX_SUFFIX_LENGTH * kv_heads * head_size
        return 2 * suffix_bytes * dtype.itemsize + (width + 1) * torch.int32.itemsize

    def __init__(self, layers: Mapping[str, Attention], width: int) -> None:
        self._width = width
        caches = _native_prefix_caches(layers, width)
        first_key = next(iter(caches.values()))[0]
        self._device = first_key.device
        _, kv_heads, self._block_size, head_size = first_key.shape
        # One allocation per pool lets one gather and one clear cover all layers.
        self._suffix = first_key.new_zeros(
            (len(caches), 2, width, _MAX_SUFFIX_LENGTH, kv_heads, head_size)
        )
        self._reorder_buffer = torch.empty_like(self._suffix)
        self._layers = {
            name: _LayerKV(paged_key, paged_value, suffix)
            for (name, (paged_key, paged_value)), suffix in zip(
                caches.items(), self._suffix.unbind(0), strict=True
            )
        }
        self._query_offsets = torch.arange(width + 1, dtype=torch.int32, device=self._device)

    @property
    def device_bytes(self) -> int:
        """Persistent device bytes owned by the pool, excluding shared prompt pages."""
        return self._query_offsets.nbytes + self._suffix.nbytes + self._reorder_buffer.nbytes

    def decode(
        self,
        block_ids: torch.Tensor,
        prompt_length: int,
        active_rows: torch.Tensor,
        suffix_length: int,
    ) -> AbstractContextManager[None]:
        """Route one synchronous eager model forward through private suffix attention."""
        _check_active_rows(active_rows, self._width, self._device)
        if prompt_length < 1 or not 1 <= suffix_length <= _MAX_SUFFIX_LENGTH:
            raise ValueError(
                "MLU Beam attention requires a nonempty prompt and one or two suffix tokens"
            )
        num_prompt_blocks = _check_prompt_blocks(
            block_ids, prompt_length, self._block_size, self._device
        )
        block_tables = block_ids[:num_prompt_blocks].expand(self._width, -1).contiguous()
        return _activate_decode(
            _DecodeContext(
                self._layers,
                block_tables,
                prompt_length,
                active_rows,
                suffix_length,
                self._query_offsets,
                self._query_offsets * prompt_length,
                self._query_offsets * suffix_length,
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


class MLUBeamAttentionBackend(TMOFlashAttentionBackend):
    """Retain the native KV layout, prefill backend, and metadata builder."""

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability | None) -> bool:
        # MLU580 exposes Cambricon capability 6.0 for the TMO kernels.
        return capability is not None and (capability.major, capability.minor) == (6, 0)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result, lse = _mlu_ops.flash_attention(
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
            return_lse=True,
            block_tables=block_tables,
        )
        if (
            lse is None
            or lse.dtype != torch.float32
            or lse.device != query.device
            or lse.shape != (query.shape[1], query.shape[0])
        ):
            raise RuntimeError("MLU Beam attention requires packed FP32 log-sum-exp")
        return result, lse.transpose(0, 1).unsqueeze(-1)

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
            result, _ = self._attend(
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
        prefix_output, prefix_lse = self._attend(
            query,
            layer_kv.paged_key,
            layer_kv.paged_value,
            output,
            decode.query_offsets,
            decode.prefix_offsets,
            decode.prompt_length,
            decode.block_tables,
        )
        packed_key, packed_value = (
            part[:, : decode.suffix_length].flatten(0, 1).contiguous() for part in suffix.unbind(0)
        )
        suffix_output, suffix_lse = self._attend(
            query,
            packed_key,
            packed_value,
            torch.empty_like(output),
            decode.query_offsets,
            decode.suffix_offsets,
            decode.suffix_length,
        )
        total_lse = torch.logaddexp(prefix_lse, suffix_lse)
        merged = (
            prefix_output.float() * (prefix_lse - total_lse).exp()
            + suffix_output.float() * (suffix_lse - total_lse).exp()
        )
        output.copy_(merged.masked_fill_(~active, 0))
        return output
