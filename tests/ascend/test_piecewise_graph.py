# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contracts for the independent native piecewise ACL Graph wrapper."""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from weakref import WeakSet

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor

from vllm_gr.platforms.npu.backend.graph import piecewise as pw

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.fixture  # type: ignore[misc]
def runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    graphs: list[Any] = []
    active = SimpleNamespace(
        available=True, cudagraph_runtime_mode=CUDAGraphMode.NONE, batch_descriptor=None
    )

    class Graph:
        def __init__(self) -> None:
            self.replay = Mock()
            self.reset = Mock()
            self.pool = None
            graphs.append(self)

    @contextmanager
    def graph(entry: Any, *, pool: Any) -> Iterator[None]:
        entry.pool = pool
        yield

    npu = SimpleNamespace(NPUGraph=Graph, graph=graph, synchronize=Mock(), empty_cache=Mock())
    offloader = SimpleNamespace(sync_prev_onload=Mock(), join_after_forward=Mock())
    counter = SimpleNamespace(num_cudagraph_captured=0)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(pw, "get_forward_context", lambda: active)
    monkeypatch.setattr(pw, "is_forward_context_available", lambda: active.available)
    monkeypatch.setattr(pw, "get_offloader", lambda: offloader)
    monkeypatch.setattr(pw, "compilation_counter", counter)
    monkeypatch.setattr(pw.AscendPiecewiseGraphWrapper, "_all_instances", WeakSet())
    yield SimpleNamespace(
        active=active, graphs=graphs, npu=npu, offloader=offloader, counter=counter
    )
    pw.AscendPiecewiseGraphWrapper.clear_all_graphs()


def wrapper(runnable: Any) -> pw.AscendPiecewiseGraphWrapper:
    config: Any = SimpleNamespace()
    return pw.AscendPiecewiseGraphWrapper(runnable, config, CUDAGraphMode.PIECEWISE)


def test_piecewise_capture_replay_and_buffer_identity(runtime: Any) -> None:
    descriptor = pw.BeamPiecewiseDescriptor(2)
    runtime.active.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    runtime.active.batch_descriptor = descriptor
    x = torch.zeros(2)
    first_fn = Mock(side_effect=lambda value: value + 1)
    second_fn = Mock(side_effect=lambda value: value * 2)
    first, second = wrapper(first_fn), wrapper(second_fn)
    pool = object()
    with pw.capture_piecewise(descriptor, pool):
        intermediate = first(x)
        output = second(intermediate)
    assert pw.piecewise_capture_count(descriptor) == 2
    assert runtime.counter.num_cudagraph_captured == 2
    assert all(g.pool is pool for g in runtime.graphs)
    x.fill_(3)
    assert first(x) is intermediate
    assert second(intermediate) is output
    assert first_fn.call_count == second_fn.call_count == 1
    assert pw.piecewise_fragment_replays(descriptor) == 2
    assert all(g.replay.call_count == 1 for g in runtime.graphs)
    assert runtime.offloader.sync_prev_onload.call_count == 4
    assert runtime.offloader.join_after_forward.call_count == 2
    with pytest.raises(RuntimeError, match="input buffers or values changed"):
        first(torch.zeros_like(x))
    assert runtime.graphs[0].replay.call_count == 1


def test_piecewise_bypass_and_startup_only(runtime: Any) -> None:
    run = Mock(spec=lambda: None, return_value=42)
    wrapped = wrapper(run)
    assert wrapped.unwrap() is run
    assert wrapped.cudagraph_wrapper is wrapped
    runtime.active.available = False
    assert wrapped() == 42
    runtime.active.available = True
    for mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
        runtime.active.cudagraph_runtime_mode = mode
        assert wrapped() == 42
    runtime.active.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    runtime.active.batch_descriptor = BatchDescriptor(1)
    with pytest.raises(RuntimeError, match="GR-owned descriptor"):
        wrapped()
    runtime.active.batch_descriptor = pw.BeamPiecewiseDescriptor(1)
    with pytest.raises(RuntimeError, match="not captured at startup"):
        wrapped()
    assert run.call_count == 3
    assert not runtime.graphs
    config: Any = SimpleNamespace()
    with pytest.raises(ValueError, match="only PIECEWISE"):
        pw.AscendPiecewiseGraphWrapper(run, config, CUDAGraphMode.FULL)


def test_piecewise_descriptor_retirement_is_owner_scoped(runtime: Any) -> None:
    a, b = pw.BeamPiecewiseDescriptor(2), pw.BeamPiecewiseDescriptor(2)
    assert a != b
    runtime.active.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    wrapped = wrapper(lambda x: x + 1)
    x = torch.zeros(2)
    for descriptor in (a, b):
        runtime.active.batch_descriptor = descriptor
        with pw.capture_piecewise(descriptor, object()):
            wrapped(x)
    runtime.npu.synchronize.side_effect = RuntimeError("sync failed")
    with pytest.raises(RuntimeError, match="sync failed"):
        pw.release_piecewise(a)
    assert pw.piecewise_capture_count(a) == 1
    runtime.graphs[0].reset.assert_not_called()
    runtime.npu.synchronize.reset_mock(side_effect=True)
    pw.release_piecewise(a)
    assert pw.piecewise_capture_count(a) == 0
    assert pw.piecewise_capture_count(b) == 1
    runtime.graphs[0].reset.assert_called_once()
    runtime.graphs[1].reset.assert_not_called()
    runtime.npu.synchronize.assert_called_once()
    runtime.active.batch_descriptor = b
    wrapped(x)
    assert pw.piecewise_fragment_replays(b) == 1
    wrapped.clear_graphs()
    runtime.graphs[1].reset.assert_called_once()
    assert pw.piecewise_capture_count(b) == 0


def test_partial_piecewise_capture_is_retired(runtime: Any) -> None:
    descriptor = pw.BeamPiecewiseDescriptor(1)
    runtime.active.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    runtime.active.batch_descriptor = descriptor
    first = wrapper(lambda x: x + 1)
    failing = wrapper(Mock(side_effect=ValueError("failed fragment")))
    x = torch.zeros(1)
    with pytest.raises(ValueError, match="failed fragment"):
        with pw.capture_piecewise(descriptor, object()):
            first(x)
            failing(x)
    assert pw.piecewise_capture_count(descriptor) == 0
    assert len(runtime.graphs) == 2
    assert all(g.reset.call_count == 1 for g in runtime.graphs)
    with pytest.raises(RuntimeError, match="not captured at startup"):
        first(x)
    with pw.capture_piecewise(descriptor, object()):
        first(x)
    assert pw.piecewise_capture_count(descriptor) == 1


def test_piecewise_capture_requires_fragments_and_matching_host_values(runtime: Any) -> None:
    descriptor = pw.BeamPiecewiseDescriptor(1)
    with pytest.raises(RuntimeError, match="captured no FX fragments"):
        with pw.capture_piecewise(descriptor, object()):
            pass
    runtime.active.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    runtime.active.batch_descriptor = descriptor
    wrapped = wrapper(lambda x, scale: x * scale)
    x = torch.ones(1)
    with pw.capture_piecewise(descriptor, object()):
        wrapped(x, scale=2)
    with pytest.raises(RuntimeError, match="input buffers or values changed"):
        wrapped(x, scale=3)
    runtime.graphs[0].replay.assert_not_called()
