# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contracts for Qwen3.5 NPU shared expert scheduling."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_gr.platforms.npu.qwen35.moe import (
    SharedExpertsOrder,
    _BeamSharedExperts,
    configure_beam_moe,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_shared_expert_launch_and_join_once(monkeypatch: pytest.MonkeyPatch) -> None:
    history: list[tuple[str, str | int]] = []

    class Event:
        def record(self, stream: str) -> None:
            history.append(("record", stream))

        def wait(self, stream: str) -> None:
            history.append(("wait", stream))

    class Scale(torch.nn.Module):  # type: ignore[misc]
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            history.append(("compute", x.shape[0]))
            return 2 * x

    shared = SimpleNamespace(
        _layer=Scale(), _moe_config=None, _mk_can_overlap_shared_experts=lambda: False
    )
    npu = SimpleNamespace(current_stream=lambda: "main", Event=Event, stream=nullcontext)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    branch = _BeamSharedExperts(shared, "aux")
    for count in (0, 128, 10240, 128, 512):
        x = torch.ones(count, 1)
        history.clear()
        # Follow MoERunner's call order, including the unconditional sync path.
        launched = branch.maybe_forward_async(x)
        branch(x, SharedExpertsOrder.NO_OVERLAP)
        history.append(("routed", count))
        if launched:
            branch.wait()
        assert torch.equal(branch.output, 2 * x)
        if count:
            assert history == [
                ("record", "main"),
                ("wait", "aux"),
                ("compute", count),
                ("record", "aux"),
                ("routed", count),
                ("wait", "main"),
            ]
        else:
            assert history == [("compute", count), ("routed", count)]
    assert branch.overlap_calls == 4


@pytest.mark.parametrize(  # type: ignore[misc]
    "fallback", [None, "tp", "ep", "sp", "dbo", "eager", "disabled", "replicated"]
)
def test_single_device_overlap_preserves_expert_weights(
    monkeypatch: pytest.MonkeyPatch, fallback: str | None
) -> None:
    from vllm import envs
    from vllm.model_executor.models import qwen3_next

    class Block(torch.nn.Module):  # type: ignore[misc]
        is_sequence_parallel = fallback == "sp"
        enable_eplb = False
        replicate_shared_expert = fallback == "replicated"

        def __init__(self) -> None:
            super().__init__()
            self.shared = torch.nn.Linear(4, 2)
            self.experts = SimpleNamespace(
                routed_experts=SimpleNamespace(quant_method=SimpleNamespace(is_monolithic=True)),
                shared_experts=SimpleNamespace(
                    enable_dbo=fallback == "dbo",
                    _disable_shared_experts_overlap=False,
                    _layer=self.shared,
                    _moe_config=None,
                    _mk_can_overlap_shared_experts=lambda: False,
                ),
                moe_config=SimpleNamespace(use_ep=fallback == "ep"),
            )

    monkeypatch.setattr(qwen3_next, "Qwen3NextSparseMoeBlock", Block)
    monkeypatch.setattr(envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", fallback == "disabled")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Stream=object, Event=object), raising=False)
    model = torch.nn.ModuleList([Block(), Block()])
    pc = SimpleNamespace(
        tensor_parallel_size=2 if fallback == "tp" else 1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=fallback == "ep",
    )
    config = SimpleNamespace(
        parallel_config=pc,
        quant_config=None,
        model_config=SimpleNamespace(enforce_eager=fallback == "eager"),
    )
    configure_beam_moe(model, config)
    branches: list[Any] = [getattr(block.experts, "_shared_experts", None) for block in model]
    if fallback is not None:
        assert branches == [None, None]
        return
    assert branches[0]._stream is branches[1]._stream
    for block, branch in zip(model, branches, strict=True):
        assert isinstance(branch, _BeamSharedExperts)
        assert branch._layer is block.shared
