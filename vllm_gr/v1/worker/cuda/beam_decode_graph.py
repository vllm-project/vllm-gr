# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Scoped CUDA Beam Forward capture and explicit replay."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import torch
from vllm.compilation.cuda_graph import CUDAGraphOptions, CUDAGraphWrapper
from vllm.config import CUDAGraphMode
from vllm.forward_context import (
    BatchDescriptor,
    get_forward_context,
    is_forward_context_available,
)

from vllm_gr.v1.worker.cuda.beam_decode_stats import observe_decode
from vllm_gr.v1.worker.cudagraph_capture import is_recoverable_capture_error


class BeamDecodeCaptureUnsupported(RuntimeError):
    """Capture was refused; startup must still verify cleanup and device health."""


def attention_graph_variant(metadata: Any) -> tuple[int, ...]:
    """Extra registry key fields for attention programs with different captured launches."""
    plan = getattr(metadata, "beam_decode_plan", None)
    if plan is not None:
        return cast(tuple[int, ...], plan.graph_variant)
    # Generic metadata predates the persistent Decode plan.
    bucket = getattr(metadata, "prefix_length_bucket", 0)
    return (bucket,) if bucket else ()


@dataclass(frozen=True, slots=True)
class BeamDecodeGraphSignature:
    batch_size: int
    beam_width: int
    num_model_rows: int
    prefix_bucket: int = 0
    launch_key: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if (
            type(self.prefix_bucket) is not int
            or self.prefix_bucket < 0
            or (self.prefix_bucket and self.launch_key and len(self.launch_key) != 3)
            or type(self.batch_size) is not int
            or type(self.beam_width) is not int
            or self.batch_size < 1
            or self.beam_width < 1
            or self.num_model_rows != self.batch_size * self.beam_width
        ):
            raise ValueError("invalid Beam Decode graph signature")

    @property
    def variant(self) -> tuple[int, ...]:
        if self.prefix_bucket or self.launch_key:
            return (self.prefix_bucket, *self.launch_key)
        return ()


class BeamDecodeGraph:
    """One engine's fixed-width graph, with a Beam-only native graph registry.

    The graph retains capture-time input and metadata views and the Beam
    context. Replay updates values at fixed addresses. The caller owns the LM head.
    """

    def __init__(self, worker: Any, width: int) -> None:
        self.worker = worker
        self.signature = BeamDecodeGraphSignature(1, width, width)
        self.descriptor = BatchDescriptor(num_tokens=width, uniform=True)
        self.context: Any = None
        self.capture_inputs: Any = None
        self.capture_attention: Any = None
        self._bindings: dict[BeamDecodeGraphSignature, tuple[Any, Any, Any]] = {}
        self._startup_signatures: dict[tuple[int, int], BeamDecodeGraphSignature] = {}
        self.capturing = False
        self.original_model = worker.model
        runnable = worker.model
        # Native FULL graphs may already contain the same descriptor for
        # ordinary attention. Beam captures must never replay those entries.
        while isinstance(runnable, CUDAGraphWrapper):
            runnable = runnable.unwrap()
        self.wrapper = _BeamDecodeModel(self, runnable)
        self._registries: dict[BeamDecodeGraphSignature, dict[Any, Any]] = {
            self.signature: self.wrapper.concrete_cudagraph_entries
        }

    def captured_shapes(self) -> list[list[int]]:
        """Report live captured shapes without selecting or modifying a registry."""
        shapes = {
            (key.batch_size, key.beam_width, key.prefix_bucket)
            for key, entries in self._registries.items()
            if any(entry.cudagraph is not None for entry in entries.values())
        }
        return [list(shape) for shape in sorted(shapes)]

    @property
    def ready(self) -> bool:
        entry = self.wrapper.concrete_cudagraph_entries.get(self.descriptor)
        return entry is not None and entry.cudagraph is not None

    def mark_startup_ready(self) -> None:
        signature = self.signature
        self._startup_signatures[signature.batch_size, signature.beam_width] = signature

    def startup_ready(self, batch_size: int, beam_width: int) -> bool:
        """Select the graph published at startup and check its capture descriptor."""
        signature = self._startup_signatures.get((batch_size, beam_width))
        if signature is None:
            return False
        return self.select(batch_size, beam_width, *signature.variant).ready

    def can_capture_native_variant(self) -> bool:
        """Allow a first native capture alongside a live specialized startup graph."""
        if self.signature.variant or self.signature in self._bindings:
            return False
        geometry = (self.signature.batch_size, self.signature.beam_width)
        startup = self._startup_signatures.get(geometry)
        if startup is None or startup == self.signature or startup not in self._bindings:
            return False
        entry = self._registries.get(startup, {}).get(self.descriptor)
        return entry is not None and entry.cudagraph is not None

    def select(
        self,
        batch_size: int,
        beam_width: int,
        prefix_bucket: int = 0,
        *launch_key: int,
    ) -> BeamDecodeGraph:
        signature = BeamDecodeGraphSignature(
            batch_size, beam_width, batch_size * beam_width, prefix_bucket, launch_key
        )
        self.signature = signature
        self.wrapper.concrete_cudagraph_entries = self._registries.setdefault(signature, {})
        self.descriptor = BatchDescriptor(num_tokens=signature.num_model_rows, uniform=True)
        return self

    def discard_geometry(self, batch_size: int, beam_width: int) -> None:
        """New input storage invalidates every length bucket for this geometry."""
        for signature in tuple(self._registries):
            if (signature.batch_size, signature.beam_width) == (batch_size, beam_width):
                self.select(batch_size, beam_width, *signature.variant).discard_selected()
        self.select(batch_size, beam_width)

    def discard_selected(self) -> None:
        """Drop a capture whose fixed input addresses cannot be reused."""
        self.wrapper.concrete_cudagraph_entries.pop(self.descriptor, None)
        self._bindings.pop(self.signature, None)
        geometry = (self.signature.batch_size, self.signature.beam_width)
        if self._startup_signatures.get(geometry) == self.signature:
            del self._startup_signatures[geometry]
        self.capture_inputs = self.capture_attention = None
        self.worker._beam_graph_keys = {signature.num_model_rows for signature in self._bindings}

    def _check_context(self) -> None:
        if self.context is not self.worker._beam_context:
            raise RuntimeError("Beam graph context changed after capture")

    def clear(self) -> None:
        """Discard graph entries and captured views after an aborted startup."""
        for entries in self._registries.values():
            entries.clear()
        self._registries.clear()
        self._startup_signatures.clear()
        self.wrapper.clear_graphs()
        self._bindings.clear()
        self.capture_inputs = self.capture_attention = None
        self.worker._beam_graph_keys = set()

    @contextmanager
    def _capture_model(self) -> Iterator[None]:
        """Route warmup and capture through the wrapper. Replay launches directly."""
        if self.worker.model is not self.original_model:
            raise RuntimeError("Beam graph capture conflicts with a foreign model owner")
        self.worker.model = self.wrapper
        self.capturing = True
        try:
            yield
        finally:
            self.capturing = False
            if self.worker.model is not self.wrapper:
                raise RuntimeError("Beam graph capture lost model ownership")
            self.worker.model = self.original_model

    # Torch is external to the checked GR boundary.
    @torch.inference_mode()  # type: ignore[misc]
    def capture(self, forward: Callable[[bool], Any]) -> None:
        """Run the caller's input adapter twice eager, then capture Forward."""
        if self.ready:
            self._check_context()
            return
        # Keep Beam captures separate from vLLM's shared pool. A pool whose
        # last graph was destroyed can remain in the allocator while captured
        # outputs are still alive; attempting to reuse it then fails. Reuse
        # our pool only while another Beam graph still owns it.
        if not any(
            getattr(entry, "cudagraph", None) is not None
            for entries in self._registries.values()
            for entry in entries.values()
        ):
            self.wrapper.graph_pool = torch.cuda.graph_pool_handle()
        self.context = self.worker._beam_context
        stream = torch.cuda.current_stream(self.worker.device)
        side = torch.cuda.Stream(device=self.worker.device)
        side.wait_stream(stream)
        try:
            with torch.cuda.stream(side), self._capture_model():
                forward(False)
                forward(False)
                try:
                    forward(True)
                except RuntimeError as error:
                    # Only a refused capture can fall back. Warmup, synchronization
                    # and restoration failures propagate regardless of their text.
                    if is_recoverable_capture_error(error):
                        raise BeamDecodeCaptureUnsupported(str(error)) from error
                    raise
            stream.wait_stream(side)
            stream.synchronize()
            if not self.ready:
                raise RuntimeError("Beam Forward did not register its startup CUDA graph")
            self._bindings[self.signature] = (
                self.context,
                self.capture_inputs,
                self.capture_attention,
            )
            self.worker._beam_graph_keys = {
                signature.num_model_rows for signature in self._bindings
            }
        except Exception:
            if self._bindings:
                # A failed capture of another batch size must not evict graphs
                # already bound to a successfully captured signature.
                self.wrapper.concrete_cudagraph_entries.pop(self.descriptor, None)
                self.capture_inputs = self.capture_attention = None
            else:
                self.clear()
            raise

    def replay(self) -> torch.Tensor:
        binding = self._bindings.get(self.signature)
        if binding is None:
            raise RuntimeError("Beam graph miss for the exact batch signature")
        self.context, self.capture_inputs, self.capture_attention = binding
        self._check_context()
        if not self.ready:
            raise RuntimeError("Beam graph replay requires successful startup capture")
        entry = self.wrapper.concrete_cudagraph_entries[self.descriptor]
        assert entry.cudagraph is not None
        entry.cudagraph.replay()
        return cast(torch.Tensor, entry.output)

    def model_forward(self, *args: Any, **kwargs: Any) -> Any:
        context = get_forward_context()
        if context.batch_descriptor != self.descriptor:
            raise RuntimeError("Beam FULL dispatch does not match the startup graph width")
        if context.batch_descriptor.num_tokens != self.signature.num_model_rows:
            raise RuntimeError("Beam FULL dispatch changed physical row geometry")
        self._check_context()
        if not self.capturing:
            raise RuntimeError("Beam FULL dispatch requires an active capture")
        self.capture_inputs = (args, kwargs)
        self.capture_attention = context.attn_metadata
        # Persistent Decode binds the same metadata to all attention
        # layers. Only the FULL call is evidence for future replays.
        metadata = next(iter(self.capture_attention.values()), None)
        plan = getattr(metadata, "beam_decode_plan", None)
        if self.signature.variant != attention_graph_variant(metadata):
            raise BeamDecodeCaptureUnsupported("Beam Decode graph variant changed")
        if plan is not None:
            with observe_decode(metadata) as observation:
                output = CUDAGraphWrapper.__call__(self.wrapper, *args, **kwargs)
            actual, reason = observation.result(plan.kind, len(self.capture_attention))
            if actual != plan.kind:
                raise BeamDecodeCaptureUnsupported(
                    f"Beam Decode planned {plan.kind}, captured {actual} ({reason})"
                )
            return output
        return CUDAGraphWrapper.__call__(self.wrapper, *args, **kwargs)


# Native vLLM stays outside the checked GR boundary.
class _BeamDecodeModel(CUDAGraphWrapper):  # type: ignore[misc]
    """Route only Beam FULL forwards into the shared component.

    Other forwards keep the original native model wrapper and its registry.
    This also permits Beam graphs when native compilation/cudagraphs are off.
    """

    def __init__(self, graph: BeamDecodeGraph, runnable: Any) -> None:
        self.graph = graph
        # Preserve native get_model()/unwrap() and capability discovery.
        super().__init__(
            runnable,
            graph.worker.vllm_config,
            CUDAGraphMode.FULL,
            CUDAGraphOptions(weak_ref_output=False),
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.graph.original_model, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if is_forward_context_available():
            context = get_forward_context()
            metadata = context.attn_metadata
            if (
                context.cudagraph_runtime_mode is CUDAGraphMode.FULL
                and isinstance(metadata, dict)
                and any(getattr(md, "is_beam_decode", False) for md in metadata.values())
            ):
                return self.graph.model_forward(*args, **kwargs)
        return self.graph.original_model(*args, **kwargs)
