# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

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
