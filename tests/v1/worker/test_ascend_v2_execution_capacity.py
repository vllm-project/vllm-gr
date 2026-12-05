# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.config import GRConfig
from vllm_gr.config.models import DeploymentOptions

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("graph_batches", "active_limit", "expected_batch"),
    [((1, 2, 4), None, 8), ((1,), None, 8), ((1,), 2, 2)],
)
def test_eager_workspaces_follow_engine_limit(
    graph_batches: tuple[int, ...], active_limit: int | None, expected_batch: int
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime

    width, vocab = 4, 32
    gr = GRConfig(
        beam_max_width=width,
        deployment=DeploymentOptions(beam_batch_sizes=graph_batches),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enforce_eager=True,
            get_vocab_size=lambda: vocab,
            get_head_size=lambda: 16,
            get_num_layers=lambda _: 2,
            get_num_kv_heads=lambda _: 2,
        ),
        parallel_config=object(),
        scheduler_config=SimpleNamespace(
            max_num_seqs=12, max_num_active_seqs=active_limit, max_num_batched_tokens=24
        ),
    )
    runtime = AscendBeamRuntime(SimpleNamespace(vllm_config=config, device=torch.device("cpu")), gr)
    runtime.initialize()
    try:
        beam, candidates = runtime.beam_workspace, runtime.candidate_workspace
        assert beam.max_batch_size == expected_batch
        assert candidates.max_rows == min(expected_batch * width, 24)
        for batch in (2, 5, 8):
            if batch <= expected_batch:
                assert beam.scores_view(batch, 1, width)[0].shape == (batch, width)
            else:
                with pytest.raises(ValueError, match="score capacity"):
                    beam.scores_view(batch, 1, width)
        suffix_bytes = 4 * 2 * expected_batch * width * 2 * 2 * 16 * 2
        assert runtime.reserved_memory_bytes() == beam.memory_bytes + candidates.memory_bytes + (
            suffix_bytes
        )
    finally:
        runtime.close()


def test_disabled_prefill_ignores_bsnd_specs_and_keeps_decode_capture() -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.acl_graph import AscendGraphManager

    gr = GRConfig(
        beam_max_width=4,
        npu_decode_execution="xllm",
        deployment=DeploymentOptions(prefill_graph_enabled=False),
    )
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=8192),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=512),
    )
    gr.write_to_vllm_config(config)
    runner = SimpleNamespace(vllm_config=config, device=torch.device("cpu"))
    graph = AscendGraphManager(runner, gr, {"bsnd_capture_specs": "512,4"})
    assert graph.buckets == graph.bsnd_specs == ()
    assert graph.extra_blocks == 0
    assert graph.decode_shapes == ((gr.beam_graph_batch_size, gr.beam_max_width),)


@pytest.mark.parametrize("full_decode", [True, False])  # type: ignore[misc]
def test_ascend_graph_plan_follows_active_sequence_limit(
    monkeypatch: pytest.MonkeyPatch, full_decode: bool
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_gr.ops import sliced_logits
    from vllm_gr.v1.worker.npu.v2.acl_graph import AscendGraphManager

    gr = GRConfig(
        beam_max_width=4,
        beam_graph_enabled=full_decode,
        beam_graph_batch_size=4,
        npu_decode_execution="xllm",
        deployment=DeploymentOptions(prefill_token_buckets=(512,), beam_batch_sizes=(1, 2, 4)),
    )
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=512),
        scheduler_config=SimpleNamespace(
            max_num_seqs=8, max_num_active_seqs=1, max_num_batched_tokens=512
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            is_attention_compiled_piecewise=lambda: True,
            cudagraph_capture_sizes=[16],
        ),
    )
    gr.write_to_vllm_config(config)
    monkeypatch.setattr(sliced_logits, "uses_direct_qwen_logits", lambda _: True)
    runner = SimpleNamespace(vllm_config=config, device=torch.device("cpu"), get_model=lambda: None)
    graph = AscendGraphManager(runner, gr, {"bsnd_capture_specs": "512,1;512,4"})

    assert graph.max_batch == 1
    assert graph.bsnd_specs == ((512, 1),)
    assert graph.decode_shapes == ()
    assert graph.piecewise_shape is None


@pytest.mark.parametrize("wrote_weight", [False, True])  # type: ignore[misc]
def test_ascend_kernel_reload_keeps_ready_only_before_writing(wrote_weight: bool) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.runner import AscendGRModelRunner

    graph = Mock()
    runner = object.__new__(AscendGRModelRunner)
    runner.model = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
    runner.model.weight.zero_()
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(quantization=None), load_config=object(), lora_config=None
    )
    runner._gr_ascend_beam = SimpleNamespace(beam_execution=None, graph_manager=graph)
    runner._gr_ready = True
    first = [("weight", torch.ones(1, 1))] if wrote_weight else []

    with pytest.raises(AttributeError, match="unknown"):
        runner.reload_weights(iter([*first, ("unknown", torch.ones(1, 1))]), None, False)

    assert runner.model.weight.item() == int(wrote_weight)
    assert runner._gr_ready is not wrote_weight
    assert graph.close.call_count == int(wrote_weight)
    graph.capture_startup.assert_not_called()


def test_ascend_projection_keeps_model_compute_logits_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm import config as vllm_config
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM

    from vllm_gr.v1.worker.npu import stage_projection
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime

    class NormalizedModel(Qwen2ForCausalLM):  # type: ignore[misc]
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.lm_head = torch.nn.Identity()
            self.logits_processor = SimpleNamespace(logits_as_input=False)

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.normalize(hidden_states)

    model = NormalizedModel()
    monkeypatch.setattr(
        stage_projection,
        "supported_projection_parts",
        lambda _: (model.lm_head, model.logits_processor),
    )
    monkeypatch.setattr(vllm_config, "set_current_vllm_config", lambda _: nullcontext())
    native = SimpleNamespace(
        vllm_config=object(), device=torch.device("cpu"), get_model=lambda: model
    )
    runtime = AscendBeamRuntime(native, GRConfig())
    hidden = torch.tensor([[3.0, 4.0]])
    monkeypatch.setattr(runtime, "_forward_hidden", lambda *_: hidden)
    assert not runtime._can_project_stage_logits()
    torch.testing.assert_close(runtime._forward((0,), (0,), (0,), None), torch.tensor([[0.6, 0.8]]))
    monkeypatch.setattr(model, "compute_logits", Qwen2ForCausalLM.compute_logits.__get__(model))
    assert runtime._can_project_stage_logits()
