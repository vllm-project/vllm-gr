# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.v1.worker.cuda.beam_selection_graph import BeamSelectionGraph

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_replay_requires_captured_width_and_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    width = 4
    parents = torch.empty(width, dtype=torch.float32)
    candidates = torch.empty((width, width), dtype=torch.float32)
    mask = torch.empty(width * width, dtype=torch.bool)
    stride = width * 2
    outputs = (torch.empty(1, stride), torch.empty(1, stride, dtype=torch.int32), stride)
    graph = Mock(spec=torch.cuda.CUDAGraph)
    selection = BeamSelectionGraph(graph, (parents, candidates, mask), Mock(), outputs)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert selection.replay(parents, candidates, mask, selection_width=width) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    assert selection.replay(parents, candidates, mask, selection_width=width - 1) is None
    assert selection.replay(parents, candidates.T, mask, selection_width=width) is None
    assert (
        selection.replay(parents, candidates.view(torch.int32), mask, selection_width=width) is None
    )
    candidates.t_()
    assert selection.replay(parents, candidates, mask, selection_width=width) is None
    candidates.t_()
    graph.replay.assert_not_called()

    result = selection.replay(parents, candidates, mask, selection_width=width)
    assert result is outputs
    graph.replay.assert_called_once_with()


def test_selection_timing_skips_single_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.v1.worker.cuda.selection_timing import fastest_cuda

    unused = Mock(side_effect=AssertionError("a single choice needs no timing"))
    monkeypatch.setattr(torch.cuda, "current_stream", unused)
    monkeypatch.setattr(torch, "Event", unused)
    assert fastest_cuda([False], unused, torch.device("cuda"), "test") is False
    unused.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("first", "second", "expected"),
    [
        # Opposite winners. The pooled medians still favor choice 1 slightly.
        ((10.0, 10.2), (10.8, 10.0), 0),
        # Only the last two choices are within 10% of the fastest.
        ((30.0, 11.0, 10.0), (30.0, 10.8, 10.0), 1),
        # A clear lead after remeasurement overrides caller preference.
        ((10.1, 10.0), (20.0, 10.0), 1),
    ],
)
def test_selection_timing_rechecks_close_medians_once(
    monkeypatch: pytest.MonkeyPatch,
    first: tuple[float, ...],
    second: tuple[float, ...],
    expected: int,
) -> None:
    from vllm_gr.v1.worker.cuda.selection_timing import fastest_cuda

    stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", Mock(return_value=stream))
    choices = list(range(len(first)))
    event = Mock()
    event.elapsed_time.side_effect = (
        (first if i < 5 else second)[(i + j) % len(choices)] for i in range(10) for j in choices
    )
    monkeypatch.setattr(torch, "Event", Mock(return_value=event))
    run = Mock()
    assert fastest_cuda(choices, run, torch.device("cuda"), "test") == expected
    assert stream.synchronize.call_count == 2
    assert run.call_count == 11 * len(choices)


def test_selection_timing_prefers_lower_median_despite_outlier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.worker.cuda.selection_timing import fastest_cuda

    stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    # Alternating AB/BA pairs. The second choice has a worse mean but a lower median.
    events: list[Mock] = []
    for ms in (5, 1, 1, 5, 5, 100, 1, 5, 5, 1):
        start, end = Mock(), Mock()
        start.elapsed_time.return_value = ms
        events.extend((start, end))
    monkeypatch.setattr(torch, "Event", Mock(side_effect=events))
    calls: list[str] = []
    assert fastest_cuda(["a", "b"], calls.append, torch.device("cuda"), "test") == "b"
    assert calls == list("ab" + "abba" * 2 + "ab")
    stream.synchronize.assert_called_once()
    for event in events:
        event.record.assert_called_once_with(stream)


@pytest.mark.parametrize(  # type: ignore[misc]
    "width,steps,case,stages",
    [
        (64, 2, "radix", ["terminal"]),
        (64, 3, "radix", ["eager", "terminal"]),
        (64, 2, "hierarchical", ["terminal"]),
        (64, 3, "hierarchical", ["eager", "terminal"]),
        (64, 3, "enforce_eager", ["eager", "terminal"]),
        (64, 3, "graphs_disabled", ["eager", "terminal"]),
        (64, 3, "allocation_oom", []),
        (64, 3, "terminal_oom", ["eager", "terminal"]),
        (32, 2, "skip", []),
        (32, 3, "radix", ["eager"]),
        (64, 1, "skip", []),
        (1, 3, "skip", []),
        (64, 3, "constrained", []),
        (64, 3, "hip", []),
    ],
)
def test_auto_radix_initializes_only_reachable_stages(
    monkeypatch: pytest.MonkeyPatch, width: int, steps: int, case: str, stages: list[str]
) -> None:
    from tests.helpers.gr_config import (
        table_constraint,
        update_worker_config,
        worker_config,
    )
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import ConstraintConfig, ConstraintMode
    from vllm_gr.v1.worker.cuda import gpu_postprocess_workspace as ws

    monkeypatch.setattr(torch.version, "hip", "test" if case == "hip" else None)
    runner = SimpleNamespace(
        device=torch.device("cuda"),
        model_config=SimpleNamespace(dtype=torch.float16, enforce_eager=case == "enforce_eager"),
        vllm_config=worker_config(
            GRConfig(
                beam_worker_decision=True,
                beam_max_width=width,
                beam_max_decode_steps=steps,
                enable_radix_topk="auto",
                beam_graph_enabled=case != "graphs_disabled",
                constraint=(
                    table_constraint(max_top_k=width)
                    if case == "constrained"
                    else ConstraintConfig(mode=ConstraintMode.NONE)
                ),
            )
        ),
    )
    key = ws.BeamPostprocessWorkspaceKey(width, width, torch.float16)
    workspace = SimpleNamespace(
        key=key,
        max_batch=1,
        max_decode_steps=steps,
        device_memory_bytes=0,
        radix_scratch=None,
        auto_group=False,
        terminal_radix=False,
        eager_radix=False,
        selected_scores=[object()],
        topk_scores=[object()],
        topk_valid_mask=[object()],
        selection_scratch=object(),
    )
    allocate = Mock(return_value=workspace)
    radix = Mock(side_effect=torch.OutOfMemoryError if case == "allocation_oom" else None)
    calibrate = Mock(return_value=(case == "radix", None))
    if case == "terminal_oom":
        calibrate.side_effect = [(True, None), torch.OutOfMemoryError]
    monkeypatch.setattr(ws.BeamPostprocessWorkspace, "allocate", allocate)
    monkeypatch.setattr("vllm_gr.ops.cuda.beam_radix_topk.allocate_beam_radix_scratch", radix)
    monkeypatch.setattr("vllm_gr.v1.worker.cuda.beam_selection_graph.calibrate_group", calibrate)
    pool = ws.initialize_beam_postprocess_workspaces(runner, max_batch=1)
    assert ws.initialize_beam_postprocess_workspaces(runner, max_batch=1) is pool
    assert pool.require(key) is workspace
    assert not allocate.call_args.kwargs["enable_radix_topk"]
    expected = {"eager": {"capture": False}, "terminal": {"capture": False, "terminal": True}}
    assert [call.kwargs for call in calibrate.call_args_list] == [expected[s] for s in stages]
    if not stages and case != "allocation_oom":
        radix.assert_not_called()
        assert workspace.radix_scratch is None
        return
    assert workspace.auto_group
    radix.assert_called_once_with(1, width, width, width, runner.device)
    assert workspace.eager_radix == (case == "radix" and "eager" in stages)
    assert workspace.terminal_radix == (case == "radix" and "terminal" in stages)
    if (
        case.endswith("_oom")
        or case in ("enforce_eager", "graphs_disabled")
        or (case == "hierarchical" and steps == 2)
    ):
        assert workspace.radix_scratch is None
    else:
        assert workspace.radix_scratch is radix.return_value
    if case == "hierarchical" and steps == 3:
        update_worker_config(runner, enable_radix_topk=True)
        with pytest.raises(RuntimeError, match="geometry changed"):
            ws.initialize_beam_postprocess_workspaces(runner, max_batch=1)
