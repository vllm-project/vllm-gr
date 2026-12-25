# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Eager Beam attention over the native paged prefix and private suffix KV."""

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
    from vllm.model_executor.layers.attention import Attention
    from vllm.platforms.interface import DeviceCapability

_MAX_SUFFIX_LENGTH = MLU_BEAM_STEPS - 1


@dataclass
class _LayerKV:
    paged_key: torch.Tensor
    paged_value: torch.Tensor
    suffix: torch.Tensor
    reorder_buffer: torch.Tensor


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


_ACTIVE_DECODE: ContextVar[_DecodeContext | None] = ContextVar("mlu_gr_decode", default=None)


class MLUBeamKVPool:
    """One eager Beam group's private KV across all native attention layers."""

    def __init__(self, layers: Mapping[str, Attention], width: int) -> None:
        if not layers or width < 1:
            raise ValueError("MLU Beam KV requires attention layers and a positive width")
        self._width = width
        self._layers: dict[str, _LayerKV] = {}
        for name, layer in layers.items():
            impl = layer.impl
            if not isinstance(impl, MLUBeamAttentionImpl):
                raise RuntimeError(f"MLU Beam attention was not selected for layer {name}")  # noqa: TRY004
            paged_key, paged_value = impl.get_beam_prefix_cache(layer)
            if not self._layers:
                self._device = paged_key.device
                self._block_size = paged_key.shape[2]
            elif paged_key.device != self._device or paged_key.shape[2] != self._block_size:
                raise ValueError("MLU Beam attention layers must share the device and block size")
            _, kv_heads, _, head_size = paged_key.shape
            suffix = paged_key.new_zeros((2, width, _MAX_SUFFIX_LENGTH, kv_heads, head_size))
            self._layers[name] = _LayerKV(paged_key, paged_value, suffix, torch.empty_like(suffix))
        self._query_offsets = torch.arange(width + 1, dtype=torch.int32, device=self._device)

    @property
    def device_bytes(self) -> int:
        """Persistent device bytes owned by the pool, excluding shared prompt pages."""
        tensors = (
            tensor
            for layer in self._layers.values()
            for tensor in (layer.suffix, layer.reorder_buffer)
        )
        return self._query_offsets.nbytes + sum(tensor.nbytes for tensor in tensors)

    def _check_active_rows(self, active_rows: torch.Tensor) -> None:
        if (
            active_rows.shape != (self._width,)
            or active_rows.device != self._device
            or active_rows.dtype != torch.bool
        ):
            raise ValueError("MLU Beam attention requires a device bool mask for its physical rows")

    @contextmanager
    def decode(
        self,
        block_ids: torch.Tensor,
        prompt_length: int,
        active_rows: torch.Tensor,
        suffix_length: int,
    ) -> Iterator[None]:
        """Route one synchronous eager model forward through private suffix attention."""
        if _ACTIVE_DECODE.get() is not None:
            raise RuntimeError("MLU Beam attention does not support nested Decode forwards")
        self._check_active_rows(active_rows)
        if prompt_length < 1 or not 1 <= suffix_length <= _MAX_SUFFIX_LENGTH:
            raise ValueError(
                "MLU Beam attention requires a nonempty prompt and one or two suffix tokens"
            )
        num_prompt_blocks = (prompt_length + self._block_size - 1) // self._block_size
        if (
            block_ids.ndim != 1
            or block_ids.device != self._device
            or block_ids.dtype != torch.int32
            or block_ids.numel() < num_prompt_blocks
        ):
            raise ValueError("MLU Beam attention requires the device int32 prompt block IDs")
        block_tables = block_ids[:num_prompt_blocks].expand(self._width, -1).contiguous()
        token = _ACTIVE_DECODE.set(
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
        try:
            yield
        finally:
            _ACTIVE_DECODE.reset(token)

    def reorder(self, parent_indices: torch.Tensor, active_rows: torch.Tensor) -> None:
        """Gather private KV from selected parents before writing the next token."""
        self._check_active_rows(active_rows)
        if (
            parent_indices.shape != (self._width,)
            or parent_indices.device != self._device
            or parent_indices.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("MLU Beam attention requires device integer parent indices")
        safe_parents = torch.where(active_rows, parent_indices, 0)
        inactive = ~active_rows[None, :, None, None, None]
        for layer in self._layers.values():
            torch.index_select(layer.suffix, 1, safe_parents, out=layer.reorder_buffer)
            layer.reorder_buffer.masked_fill_(inactive, 0)
            layer.suffix.copy_(layer.reorder_buffer)

    def reset(self) -> None:
        """Clear the suffix at a request boundary."""
        for layer in self._layers.values():
            layer.suffix.zero_()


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
