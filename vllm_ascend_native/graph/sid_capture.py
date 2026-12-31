# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Per-capture bindings. Never persist a model or an NPU tensor in a process global."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..attention.metadata import BeamDecodeMetadata

_ACTIVE: ContextVar[DecodeBindings | None] = ContextVar("ascend_sid_decode", default=None)


def active_decode() -> DecodeBindings | None:
    return _ACTIVE.get()


@dataclass(slots=True)
class DecodeBindings:
    """Match a fused QKV producer to its own attention consumer by storage identity."""

    metadata: BeamDecodeMetadata
    _weights: dict[tuple[int, int], str | None]
    _pending: dict[str, tuple[int, int, int]] = field(default_factory=dict, init=False)
    hits: set[str] = field(default_factory=set, init=False)

    @classmethod
    def from_model(cls, model, metadata) -> DecodeBindings:
        weights: dict[tuple[int, int], str | None] = {}
        for mod in model.modules():
            name = getattr(getattr(mod, "attn", None), "layer_name", None)
            if name not in metadata.suffix_caches:
                continue
            q = getattr(getattr(mod, "q_norm", None), "weight", None)
            k = getattr(getattr(mod, "k_norm", None), "weight", None)
            if q is not None and k is not None:
                key = (q.data_ptr(), k.data_ptr())
                # Shared norm weights do not identify a unique layer.
                weights[key] = None if key in weights else name
        return cls(metadata, weights)

    def start_capture(self) -> None:
        """Drop warmup observations before recording the actual graph."""
        self._pending.clear()
        self.hits.clear()

    def destination(self, q_weight, k_weight, x, kv_size):
        layer = self._weights.get((q_weight.data_ptr(), k_weight.data_ptr()))
        if layer is None:
            return None
        step = self.metadata.step_tensor
        if (
            step is None
            or step.device != x.device
            or step.dtype != torch.int32
            or step.shape != (1,)
            or self.metadata.beam_slots is None
        ):
            return None
        k, v = self.metadata.suffix_caches[layer]
        b, w, h, steps, d = k.shape
        if (
            v.shape != k.shape
            or x.shape[0] != b * w
            or kv_size != h * d
            or d != 128
            or not k.is_contiguous()
            or not v.is_contiguous()
            or abs(k.data_ptr() - v.data_ptr()) < k.numel() * k.element_size()
            or k.device != x.device
            or v.device != x.device
            or k.dtype != x.dtype
            or v.dtype != x.dtype
            or k.numel() >= 2**31
        ):
            return None
        return layer, k, v, step

    def record(self, layer: str, query, key, value) -> None:
        self._pending[layer] = (query.data_ptr(), key.data_ptr(), value.data_ptr())

    def consume(self, layer: str, query, key, value) -> bool:
        expected = self._pending.pop(layer, None)
        if expected is None or not all(t.is_contiguous() for t in (query, key, value)):
            return False
        if expected != (query.data_ptr(), key.data_ptr(), value.data_ptr()):
            return False
        self.hits.add("qkv")
        return True


@contextmanager
def bind_decode(bindings: DecodeBindings | None):
    token = _ACTIVE.set(bindings)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
