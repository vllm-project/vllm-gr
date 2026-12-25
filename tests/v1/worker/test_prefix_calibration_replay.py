# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA V2 startup must finish temporary graph work before serving capture."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.gr_config import table_constraint, worker_config
from vllm_gr.config import GRConfig
from vllm_gr.v1.attention.backends import beam_prefix_calibrate as calibration
from vllm_gr.v1.worker import gr_gc
from vllm_gr.v1.worker.cuda.v2 import gpu_model_runner_v2_patch as v2
from vllm_gr.v1.worker.cuda.v2 import gpu_prefill_graph_runner_v2 as prefill


def _runner(steps: int) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        vllm_config=worker_config(
            GRConfig(
                beam_max_width=4,
                beam_max_decode_steps=steps,
                beam_worker_decision=True,
                beam_graph_enabled=True,
                constraint=table_constraint(),
            ),
            SimpleNamespace(
                scheduler_config=SimpleNamespace(async_scheduling=True, max_num_seqs=4)
            ),
        ),
        cudagraph_manager=None,
        capture_gr_startup=Mock(),
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("steps", [1, 3])  # type: ignore[misc]
def test_calibration_across_profile_and_serving_capture(
    monkeypatch: pytest.MonkeyPatch, steps: int
) -> None:
    worker = _runner(steps)
    initialize = Mock(return_value=None)
    monkeypatch.setattr(calibration, "_initialize_prefix_calibration", initialize)
    monkeypatch.setattr(prefill, "install_prefill_graph_manager_v2", Mock())
    monkeypatch.setattr(gr_gc, "freeze_gc_after_graph_capture", Mock())
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda: (4096, 8192))

    def native(runner: Any, *, profile_only: bool) -> int:
        assert initialize.call_count == (1 if steps > 1 else 0)
        return 0

    capture = v2.make_patched_capture_model_v2(native)
    capture(worker, profile_only=True)
    capture(worker, profile_only=False)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.gpu_test  # type: ignore[misc]
def test_same_stream_calibration_and_prefill_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires NVIDIA CUDA")

    worker = _runner(3)
    stream = torch.cuda.Stream()
    serving = torch.cuda.CUDAGraph()
    x = torch.ones((128, 128), device="cuda")
    out = torch.empty_like(x)
    events: list[str] = []

    def measure(runner: Any) -> None:
        # Like a calibration miss, destroy a temporary graph on the same
        # stream. No attention kernels or model weights are needed.
        probe = torch.cuda.CUDAGraph()
        with torch.cuda.graph(probe, stream=stream):
            out.zero_()
        del probe
        events.append("calibrated")

    def native(runner: Any) -> int:
        # Fail before risking a stale workspace on a regressed build.
        assert events == ["calibrated"]
        with torch.cuda.stream(stream):
            torch.mm(x, x, out=out)
        with torch.cuda.graph(serving, stream=stream):
            torch.mm(x, x, out=out)
        events.append("captured")
        return 0

    def decode(fallback: bool, *, profile_only: bool) -> None:
        calibration.ensure_prefix_calibration(worker)

    monkeypatch.setattr(calibration, "_initialize_prefix_calibration", measure)
    monkeypatch.setattr(prefill, "install_prefill_graph_manager_v2", lambda _: None)
    monkeypatch.setattr(gr_gc, "freeze_gc_after_graph_capture", lambda _: None)
    worker.capture_gr_startup = decode
    v2.make_patched_capture_model_v2(native)(worker)
    assert events == ["calibrated", "captured"]
    x.fill_(2)
    serving.replay()
    torch.testing.assert_close(out, torch.full_like(out, 512))
