# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Event timing across real ACL Graph replays and the terminal result fence."""

import math
from types import SimpleNamespace

import pytest
import torch

from vllm_gr.v1.metrics import telemetry
from vllm_gr.v1.metrics.npu import NPUStageMetrics

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


def test_npu_graph_events_preserve_output_and_are_reusable(monkeypatch: pytest.MonkeyPatch) -> None:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    monkeypatch.setenv("VLLM_GR_METRICS_ENABLED", "1")
    telemetry.metrics_config.cache_clear()
    try:
        torch.manual_seed(53)
        inputs = torch.randn((128, 128), device="npu", dtype=torch.float32)
        weight = torch.eye(128, device="npu", dtype=torch.float32) * 2
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            for _ in range(3):
                torch.mm(inputs, weight)
            stream.synchronize()  # Warmup only; not a per-request timing fence.
            graph = torch_npu.npu.NPUGraph()
            with torch_npu.npu.graph(graph, stream=stream):
                output = torch.mm(inputs, weight)
            graph.replay()
            expected = output.cpu()
        stream.synchronize()
        metrics = NPUStageMetrics(inputs.device)
        reference = [
            (torch_npu.npu.Event(enable_timing=True), torch_npu.npu.Event(enable_timing=True))
            for _ in range(3)
        ]
        for generation in (1, 2):
            with torch.npu.stream(stream):
                for index in range(3):
                    reference[index][0].record()
                    metrics.begin(
                        SimpleNamespace(
                            stage_index=index,
                            owner_generation=generation,
                            beam_params=SimpleNamespace(max_tokens=3),
                        )
                    )
                    graph.replay()
                    metrics.stop("forward")
                    metrics.finish_stage()
                    reference[index][1].record()
                actual = output.cpu()  # The existing terminal result D2H model.
            values = metrics.consume()
            assert values is not None and len(values["stages"]) == 3
            assert [value["sid_level"] for value in values["stages"]] == [1, 2, 3]
            assert all(
                math.isfinite(value["stage_seconds"]) and value["stage_seconds"] > 0
                for value in values["stages"]
            )
            assert all(value["timings"]["forward"] > 0 for value in values["stages"])
            # Independent outer intervals bracket the production measurements.
            # Reading them uses the same terminal D2H, without another wait.
            for value, (start, end) in zip(values["stages"], reference, strict=True):
                seconds = start.elapsed_time(end) / 1000
                assert value["timings"]["forward"] <= value["stage_seconds"] + 1e-5
                assert value["stage_seconds"] <= seconds + 1e-5
                assert seconds - value["stage_seconds"] < max(0.002, seconds * 0.2)
            assert len(metrics.events) == 3
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        telemetry.metrics_config.cache_clear()
