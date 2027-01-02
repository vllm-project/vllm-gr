# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check Decode Graph cache updates with simulated device capture failures."""

import sys
from contextlib import nullcontext
from runpy import run_path
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("failure_phase", ["warmup", "capture"])  # type: ignore[misc]
def test_failed_decode_capture_keeps_all_existing_prompt_lengths(
    monkeypatch: pytest.MonkeyPatch,
    failure_phase: str,
) -> None:
    backend = ModuleType("vllm_mlu.compilation.mlu_graph")
    setattr(backend, "preserve_pinned_memory", nullcontext)
    with monkeypatch.context() as vendor:
        vendor.setitem(sys.modules, backend.__name__, backend)
        source = run_path(str(REPO_ROOT / "vllm_gr/v1/worker/mlu/decode_graph.py"))

    device = torch.device("cpu")
    tokens = torch.tensor([0])
    active_rows = torch.tensor([True])
    captured = [Mock() for _ in range(4)]
    retried = Mock()
    mlu = Mock()
    mlu.MLUGraph.side_effect = (
        [*captured, Mock(), retried] if failure_phase == "capture" else [*captured, retried]
    )
    mlu.graph.return_value = nullcontext()
    monkeypatch.setattr(torch, "mlu", mlu, raising=False)
    forward = Mock(return_value=tokens)
    graph = source["MLUBeamDecodeGraph"](device, forward)
    for prompt_length in range(16, 20):
        graph.run(tokens, tokens, tokens, prompt_length, active_rows, 1)
    before = graph.status()

    error = RuntimeError("injected Decode Graph failure")
    forward.side_effect = [error] if failure_phase == "warmup" else [tokens, error]
    with pytest.raises(RuntimeError, match="injected Decode Graph failure"):
        graph.run(tokens, tokens, tokens, 20, active_rows, 1)

    assert graph.status() == before
    mlu.current_stream.assert_not_called()
    for entry in captured:
        entry.reset.assert_not_called()

    forward.side_effect = None
    assert graph.run(tokens, tokens, tokens, 20, active_rows, 1) is tokens
    assert graph.status()["captured"] == {str(length): [1] for length in range(17, 21)}
    assert graph.status()["evictions"] == 1
    mlu.current_stream.return_value.synchronize.assert_called_once_with()
    captured[0].reset.assert_called_once_with()
    retried.replay.assert_called_once_with()
