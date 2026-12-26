# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Schedule Qwen3.5 shared experts on a model-owned NPU stream."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm import envs
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class _BeamSharedExperts(SharedExperts):
    """Use the existing MoE runner's launch and join points during ACL capture."""

    def __init__(self, shared: SharedExperts, stream: torch.npu.Stream) -> None:
        super().__init__(
            shared._layer,
            moe_config=shared._moe_config,
            enable_dbo=False,
            mk_can_overlap_shared_experts=shared._mk_can_overlap_shared_experts,
        )
        self._stream = stream
        self.overlap_calls = 0
        self._input_ready = torch.npu.Event()
        self._output_ready = torch.npu.Event()

    def _determine_shared_experts_order(self, hidden_states: torch.Tensor) -> SharedExpertsOrder:
        if hidden_states.shape[0] == 0:
            return SharedExpertsOrder.NO_OVERLAP
        return SharedExpertsOrder.MULTI_STREAM_OVERLAPPED

    def maybe_forward_async(self, shared_experts_input: torch.Tensor) -> bool:
        order = self._determine_shared_experts_order(shared_experts_input)
        if order != SharedExpertsOrder.MULTI_STREAM_OVERLAPPED:
            return False
        self._input_ready.record(torch.npu.current_stream())
        with torch.npu.stream(self._stream):
            self._input_ready.wait(self._stream)
            # SharedExperts.forward skips the runner's subsequent NO_OVERLAP call.
            self(shared_experts_input, order)
            self._output_ready.record(self._stream)
        self.overlap_calls += 1
        return True

    def wait(self) -> None:
        self._output_ready.wait(torch.npu.current_stream())


def configure_beam_moe(model: torch.nn.Module, vllm_config: VllmConfig) -> None:
    """Overlap shared experts with upstream routing on a single NPU."""
    from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock

    pc = vllm_config.parallel_config
    if (
        vllm_config.model_config.enforce_eager
        or vllm_config.quant_config is not None
        or (pc.tensor_parallel_size, pc.pipeline_parallel_size, pc.data_parallel_size) != (1, 1, 1)
        or pc.enable_expert_parallel
        or envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM
    ):
        return
    stream = None
    for block in list(model.modules()):
        if not isinstance(block, Qwen3NextSparseMoeBlock):
            continue
        runner = block.experts
        shared = runner.shared_experts
        if (
            shared is None
            or isinstance(shared, _BeamSharedExperts)
            or block.is_sequence_parallel
            or block.enable_eplb
            or block.replicate_shared_expert
            or runner.moe_config.use_ep
            or shared.enable_dbo
            or shared._disable_shared_experts_overlap
            or not runner.routed_experts.quant_method.is_monolithic
        ):
            continue
        if stream is None:
            stream = torch.npu.Stream()
        runner._shared_experts = _BeamSharedExperts(shared, stream)
