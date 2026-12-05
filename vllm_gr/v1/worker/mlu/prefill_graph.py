# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Capture only the model forward of native Cambricon stage-zero Prefill."""

from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.forward_context import get_forward_context
from vllm_mlu.compilation.mlu_graph import preserve_pinned_memory
from vllm_mlu.v1.attention.backends.tmo_flash_attn import TMOFlashAttentionMetadata

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_MAX_SHAPES = 4
_MAX_HOST_METADATA_ITEMS = 256


class _UnsupportedPrefillMetadata(ValueError):
    pass


class _ForwardLayout:
    """Keep captured pointers alive and compare host metadata by value."""

    def __init__(self) -> None:
        self.tensors: list[torch.Tensor] = []
        self.host_buffers: list[tuple[np.ndarray | torch.Tensor, tuple]] = []
        self._tensor_layout: dict[int, tuple] = {}
        self._objects: dict[int, tuple] = {}

    def describe(self, value):
        if value is None or isinstance(value, (bool, int, float, str, torch.dtype)):
            return value
        if isinstance(value, Enum):
            return type(value), value.name
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            if value.size > _MAX_HOST_METADATA_ITEMS:
                raise _UnsupportedPrefillMetadata("large NumPy metadata")
            contents = _host_contents(value)
            self.host_buffers.append((value, contents))
            return value.dtype, value.shape, contents
        if isinstance(value, torch.Tensor):
            return self._describe_tensor(value)
        if isinstance(value, (tuple, list)):
            return tuple(self.describe(item) for item in value)
        if is_dataclass(value):
            existing = self._objects.get(id(value))
            if existing is None:
                attributes = (
                    vars(value).items()
                    if hasattr(value, "__dict__")
                    else ((field.name, getattr(value, field.name)) for field in fields(value))
                )
                existing = tuple((name, self.describe(item)) for name, item in attributes)
                self._objects[id(value)] = existing
            return existing
        raise _UnsupportedPrefillMetadata(type(value).__name__)

    def _describe_tensor(self, tensor: torch.Tensor) -> tuple:
        signature = self._tensor_layout.get(id(tensor))
        if signature is not None:
            return signature
        if tensor.device.type == "mlu":
            self.tensors.append(tensor)
            contents = (tensor.data_ptr(), tensor.stride())
        elif tensor.device.type == "cpu" and tensor.numel() <= _MAX_HOST_METADATA_ITEMS:
            contents = _host_contents(tensor)
            self.host_buffers.append((tensor, contents))
        else:
            raise _UnsupportedPrefillMetadata("unexpected Prefill metadata tensor")
        signature = (tensor.device, tensor.dtype, tensor.shape, contents)
        self._tensor_layout[id(tensor)] = signature
        return signature


def _host_contents(buffer: np.ndarray | torch.Tensor) -> tuple:
    return tuple(buffer.reshape(-1).tolist())


@dataclass(slots=True)
class _PrefillReplay:
    graph: torch.mlu.MLUGraph
    hidden: torch.Tensor
    signature: tuple
    bindings: _ForwardLayout


class MLUBeamPrefillGraph:
    """Reuse graphs while the native attention buffers retain their addresses.

    The native Runner stages inputs, updates block tables and builds attention
    metadata on each request. Cold and cached queries have separate entries.
    """

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._stream = torch.mlu.Stream(device=device)
        self._entries: OrderedDict[tuple[int, int, str], _PrefillReplay] = OrderedDict()
        self._replayed: Counter[tuple[int, int, str]] = Counter()
        self._fallback: Counter[str] = Counter()
        self._captures = 0
        self._replays = 0
        self._evictions = 0

    @contextmanager
    def wrap(self, model: torch.nn.Module) -> Iterator[None]:
        forward = model.forward

        def graph_forward(**inputs):
            return self._run(forward, inputs)

        model.forward = graph_forward
        try:
            yield
        finally:
            model.forward = forward

    def _run(self, forward: Callable, inputs: dict) -> torch.Tensor:
        context = get_forward_context()
        attention = context.attn_metadata
        slots = context.slot_mapping
        if not isinstance(attention, dict) or not isinstance(slots, dict):
            self._fallback["attention_layout"] += 1
            return forward(**inputs)
        first = next(
            (
                metadata
                for metadata in attention.values()
                if isinstance(metadata, TMOFlashAttentionMetadata)
            ),
            None,
        )
        if first is None:
            self._fallback["attention_layout"] += 1
            return forward(**inputs)

        key = first.max_seq_len, first.max_query_len, str(first.infer_mode)
        layout = _ForwardLayout()
        try:
            signature = (
                tuple((name, layout.describe(value)) for name, value in inputs.items()),
                tuple((name, layout.describe(value)) for name, value in attention.items()),
                tuple((name, layout.describe(value)) for name, value in slots.items()),
            )
        except _UnsupportedPrefillMetadata:
            self._fallback["unsupported_metadata"] += 1
            return forward(**inputs)

        entry = self._entries.get(key)
        if entry is None:
            if len(self._entries) == _MAX_SHAPES:
                torch.mlu.current_stream(self._device).synchronize()
                self._release(next(iter(self._entries)))
                self._evictions += 1
            # Warm the native forward on the new query slots before capture.
            # Replay writes those same slots and leaves cached pages untouched.
            forward(**inputs)
            graph = torch.mlu.MLUGraph()
            with preserve_pinned_memory(), torch.mlu.graph(graph, stream=self._stream):
                hidden = forward(**inputs)
            entry = self._entries[key] = _PrefillReplay(graph, hidden, signature, layout)
            self._captures += 1
        elif entry.signature != signature:
            self._fallback["changed_metadata"] += 1
            return forward(**inputs)
        elif any(
            _host_contents(buffer) != values for buffer, values in entry.bindings.host_buffers
        ):
            self._fallback["changed_host_buffers"] += 1
            return forward(**inputs)

        self._entries.move_to_end(key)
        entry.graph.replay()
        self._replayed[key] += 1
        self._replays += 1
        return entry.hidden

    def status(self) -> dict:
        return {
            "captured": [list(key) for key in self._entries],
            "replayed": {
                f"{seq}:{query}:{kind}": n for (seq, query, kind), n in self._replayed.items()
            },
            "captures": self._captures,
            "replays": self._replays,
            "evictions": self._evictions,
            "fallback": dict(self._fallback),
        }

    def _release(self, key: tuple[int, int, str]) -> None:
        entry = self._entries.pop(key)
        entry.graph.reset()
        self._replayed.pop(key, None)

    def close(self) -> None:
        if self._entries:
            torch.mlu.current_stream(self._device).synchronize()
        for key in tuple(self._entries):
            self._release(key)
