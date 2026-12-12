# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Startup-only native ACL Graphs for vLLM's piecewise FX fragments.

Attention remains an opaque eager operator between the captured fragments.
The GR runner owns the descriptor, graph pool and persistent input buffers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar
from weakref import WeakSet

import torch
from vllm.compilation.counter import compilation_counter
from vllm.config import CUDAGraphMode
from vllm.forward_context import (
    BatchDescriptor,
    get_forward_context,
    is_forward_context_available,
)
from vllm.model_executor.offloader.base import get_offloader

if TYPE_CHECKING:
    from vllm.compilation.cuda_graph import CUDAGraphOptions
    from vllm.config import VllmConfig


@dataclass(frozen=True)
class BeamPiecewiseDescriptor(BatchDescriptor):
    """Separate GR-owned addresses from other equal-sized native graph keys."""

    owner: object = field(default_factory=object, repr=False)


@dataclass
class _GraphEntry:
    batch_descriptor: BeamPiecewiseDescriptor
    cudagraph: Any
    output: Any
    inputs: tuple[Any, ...]
    replays: int = 0


@dataclass(frozen=True)
class _Capture:
    descriptor: BeamPiecewiseDescriptor
    pool: Any


_capture: ContextVar[_Capture | None] = ContextVar("ascend_piecewise_capture", default=None)


def _argument_key(value: Any) -> Any:
    # A replay cannot relocate its input storage or change host launch values.
    if isinstance(value, torch.Tensor):
        return (value.data_ptr(), value.shape, value.stride(), value.dtype, value.device)
    if isinstance(value, (tuple, list)):
        return type(value), tuple(_argument_key(v) for v in value)
    if isinstance(value, dict):
        return type(value), tuple((k, _argument_key(v)) for k, v in value.items())
    if isinstance(value, torch.SymInt):
        return int, int(value)
    if isinstance(value, torch.SymFloat):
        return float, float(value)
    if isinstance(value, torch.SymBool):
        return bool, bool(value)
    if value is None or isinstance(value, (int, float, bool, str, torch.dtype, torch.device)):
        return type(value), value
    return type(value), id(value)


def _input_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, ...]:
    return _argument_key(args), _argument_key(kwargs)


def _release_entries(entries: list[_GraphEntry]) -> None:
    if not entries:
        return
    # All entries belong to the current single-rank worker device. Do not
    # reset graph-owned storage until its last replay has finished.
    torch.npu.synchronize()
    with ExitStack() as stack:
        for entry in entries:
            stack.callback(entry.cudagraph.reset)


def piecewise_capture_count(descriptor: BeamPiecewiseDescriptor) -> int:
    return sum(
        descriptor in wrapper.concrete_cudagraph_entries
        for wrapper in tuple(AscendPiecewiseGraphWrapper._all_instances)
    )


def piecewise_fragment_replays(descriptor: BeamPiecewiseDescriptor) -> int:
    """Count actual fragment graph replays, independently of stage dispatch."""
    return sum(
        wrapper.concrete_cudagraph_entries[descriptor].replays
        for wrapper in tuple(AscendPiecewiseGraphWrapper._all_instances)
        if descriptor in wrapper.concrete_cudagraph_entries
    )


def release_piecewise(descriptor: BeamPiecewiseDescriptor) -> None:
    """Synchronize and retire only the graphs owned by this GR descriptor."""
    entries = []
    for wrapper in tuple(AscendPiecewiseGraphWrapper._all_instances):
        entry = wrapper.concrete_cudagraph_entries.pop(descriptor, None)
        if entry is not None:
            entries.append(entry)
    _release_entries(entries)


@contextmanager
def capture_piecewise(descriptor: BeamPiecewiseDescriptor, pool: Any) -> Iterator[None]:
    """Allow capture during one startup forward; never capture from serving."""
    if _capture.get() is not None:
        raise RuntimeError("Nested Ascend piecewise capture is unsupported")
    if piecewise_capture_count(descriptor):
        raise RuntimeError("Release the Ascend piecewise descriptor before recapturing")
    token = _capture.set(_Capture(descriptor, pool))
    try:
        try:
            yield
            if not piecewise_capture_count(descriptor):
                raise RuntimeError("Ascend piecewise forward captured no FX fragments")
        finally:
            _capture.reset(token)
    except BaseException as error:
        try:
            release_piecewise(descriptor)
        except Exception as cleanup_error:
            error.add_note(f"Piecewise graph cleanup failed: {cleanup_error}")
        raise


class AscendPiecewiseGraphWrapper:
    """vLLM 0.34 AbstractStaticGraphWrapper for PIECEWISE mode only.

    A matching forward context selects a graph owned by the GR runner.
    NONE/FULL contexts execute the underlying fragment, including inside
    GR's existing outer FULL/PREFILL captures.
    """

    _all_instances: ClassVar[WeakSet[AscendPiecewiseGraphWrapper]] = WeakSet()

    def __init__(
        self,
        runnable: Callable[..., Any],
        vllm_config: VllmConfig,
        runtime_mode: CUDAGraphMode,
        cudagraph_options: CUDAGraphOptions | None = None,
    ) -> None:
        if runtime_mode != CUDAGraphMode.PIECEWISE:
            raise ValueError("Ascend static graph wrapper supports only PIECEWISE mode")
        self.runnable = runnable
        self.vllm_config = vllm_config
        self.runtime_mode = runtime_mode
        self.cudagraph_options = cudagraph_options
        self.concrete_cudagraph_entries: dict[BeamPiecewiseDescriptor, _GraphEntry] = {}
        self._all_instances.add(self)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "runnable"), name)

    def unwrap(self) -> Callable[..., Any]:
        return self.runnable.unwrap() if hasattr(self.runnable, "unwrap") else self.runnable

    @property
    def cudagraph_wrapper(self) -> AscendPiecewiseGraphWrapper:
        return self

    def clear_graphs(self) -> None:
        entries = list(self.concrete_cudagraph_entries.values())
        self.concrete_cudagraph_entries.clear()
        _release_entries(entries)

    @classmethod
    def clear_all_graphs(cls) -> None:
        entries: list[_GraphEntry] = []
        for wrapper in tuple(cls._all_instances):
            entries.extend(wrapper.concrete_cudagraph_entries.values())
            wrapper.concrete_cudagraph_entries.clear()
        _release_entries(entries)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not is_forward_context_available():
            return self.runnable(*args, **kwargs)
        context = get_forward_context()
        if context.cudagraph_runtime_mode != self.runtime_mode:
            return self.runnable(*args, **kwargs)
        descriptor = context.batch_descriptor
        if not isinstance(descriptor, BeamPiecewiseDescriptor):
            raise RuntimeError("Ascend piecewise execution requires a GR-owned descriptor")
        inputs = _input_key(args, kwargs)
        entry = self.concrete_cudagraph_entries.get(descriptor)
        if entry is not None:
            if entry.inputs != inputs:
                raise RuntimeError("Ascend piecewise graph input buffers or values changed")
            get_offloader().sync_prev_onload()
            entry.cudagraph.replay()
            entry.replays += 1
            return entry.output
        capture = _capture.get()
        if capture is None or capture.descriptor != descriptor:
            raise RuntimeError("Ascend piecewise graph was not captured at startup")
        graph = torch.npu.NPUGraph()
        try:
            offloader = get_offloader()
            offloader.sync_prev_onload()
            with torch.npu.graph(graph, pool=capture.pool):
                output = self.runnable(*args, **kwargs)
                offloader.join_after_forward()
        except BaseException as error:
            try:
                graph.reset()
            except Exception as cleanup_error:
                error.add_note(f"Piecewise fragment cleanup failed: {cleanup_error}")
            raise
        # Keep outputs alive for subsequent fragments and replays. The
        # worker's graph memory probe accounts for their storage; no vendor
        # weak-reference tensor extension is needed.
        self.concrete_cudagraph_entries[descriptor] = _GraphEntry(descriptor, graph, output, inputs)
        compilation_counter.num_cudagraph_captured += 1
        return output
