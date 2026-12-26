# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Real NPU direct-worker checkpoint reload and derived LM-head refresh."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.l2, pytest.mark.npu_test, pytest.mark.model_test]


def test_qwen3_moe_native_weight_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.utils.network_utils import get_distributed_init_method, get_open_port

    from vllm_gr.platforms.npu.backend.attention.metadata import AscendAttentionMetadata
    from vllm_gr.platforms.npu.backend.beam.projection import (
        StageProjection,
        StageVocabulary,
    )
    from vllm_gr.platforms.npu.backend.beam.runner import AscendBeamExecution
    from vllm_gr.platforms.npu.backend.ops.layers import AscendRotaryEmbedding
    from vllm_gr.platforms.npu.backend.worker.worker import AscendWorker
    from vllm_gr.platforms.npu.gr import output as gr_output

    # Same local one-layer geometry as the real tiny-MoE Beam fixture. Both
    # checkpoints are ordinary HF checkpoints, never dummy-weight loads.
    torch.manual_seed(42)
    hf_config = Qwen3MoeConfig(
        vocab_size=2048,
        hidden_size=2048,
        intermediate_size=1024,
        moe_intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    model = Qwen3MoeForCausalLM(hf_config).to(torch.bfloat16)
    first = tmp_path / "checkpoint-a"
    second = tmp_path / "checkpoint-b"
    model.save_pretrained(first)
    expert_params = [p for name, p in model.named_parameters() if ".experts." in name]
    assert expert_params
    with torch.no_grad():
        for parameter in expert_params:
            parameter.mul_(0.5)
        model.lm_head.weight.neg_()
    model.save_pretrained(second)
    del model

    config = EngineArgs(
        model=str(first),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=512,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        block_size=128,
        gpu_memory_utilization=0.5,
    ).create_engine_config()
    worker = AscendWorker(
        config, 0, 0, get_distributed_init_method("127.0.0.1", get_open_port()), True
    )
    runner = None
    try:
        worker.init_device()
        worker.load_model()
        runner = worker.model_runner
        native_model = worker.get_model()
        experts = [layer for layer in native_model.modules() if isinstance(layer, RoutedExperts)]
        assert len(experts) == 1
        routed = experts[0]
        assert routed.w13_weight.shape == (4, 2048, 1024)
        assert routed.w2_weight.shape == (4, 512, 2048)
        before_w13 = routed.w13_weight.detach().cpu().clone()
        before_w2 = routed.w2_weight.detach().cpu().clone()
        before_head = native_model.lm_head.weight.detach().cpu().clone()

        # An explicit compact SID mapping isolates checkpoint/projection
        # lifetime from tokenizer parsing (covered by the Beam tests).
        vocab = StageVocabulary(
            2048,
            4,
            tuple(
                torch.arange(start, start + 4, dtype=torch.long, device=worker.device)
                for start in (1, 5, 9)
            ),
        )
        execution = AscendBeamExecution(
            runner, SimpleNamespace(beam_sid_stage_vocab=False), {}, output_handler=gr_output
        )
        execution.stage_lm_head = True
        execution.sid_vocab = vocab
        execution.projection = StageProjection.from_model(native_model, vocab)
        runner.beam_execution = execution
        execution.assert_drained()
        old_projection = execution.projection
        before_rows = tuple(weight.detach().cpu().clone() for weight in old_projection.weights)
        probe = torch.ones((1, 2048), dtype=torch.bfloat16, device=worker.device)
        before_projection = old_projection.compute_logits(probe, 1).cpu()

        # Fresh causal forward with no persistent KV or admitted requests.
        # This is the actual owned model boundary, not a mocked native loader.
        metadata = AscendAttentionMetadata((0, 3), (3,), None, None, runner._mask())
        before_logits = runner._forward((1, 2, 3), (0, 1, 2), (2,), metadata).cpu()
        # RoPE is a derived, nonpersistent buffer. The layerwise loader
        # must restore it even though the checkpoint supplies no RoPE weights.
        rope = next(m for m in native_model.modules() if isinstance(m, AscendRotaryEmbedding))
        before_rope = rope.cos_sin_cache.cpu()
        worker.reload_weights(weights_path=str(second))
        torch.npu.synchronize()

        assert runner._weights_valid
        assert not runner.requests
        assert worker.get_model() is native_model
        torch.testing.assert_close(rope.cos_sin_cache.cpu(), before_rope, rtol=0, atol=0)
        # Checkpoint-format reload must restore canonical expert layouts and
        # then return the parameters to the same grouped-matmul layout.
        assert routed.w13_weight.shape == before_w13.shape
        assert routed.w2_weight.shape == before_w2.shape
        torch.testing.assert_close(routed.w13_weight.cpu(), before_w13 * 0.5, rtol=0, atol=0)
        torch.testing.assert_close(routed.w2_weight.cpu(), before_w2 * 0.5, rtol=0, atol=0)
        torch.testing.assert_close(native_model.lm_head.weight.cpu(), -before_head, rtol=0, atol=0)

        assert execution.projection is not old_projection
        assert not old_projection.weights and not old_projection.biases
        for actual, expected in zip(execution.projection.weights, before_rows):
            torch.testing.assert_close(actual.cpu(), -expected, rtol=0, atol=0)
        after_projection = execution.projection.compute_logits(probe, 1).cpu()
        torch.testing.assert_close(after_projection, -before_projection, rtol=0, atol=0)

        after_logits = runner._forward((1, 2, 3), (0, 1, 2), (2,), metadata).cpu()
        assert torch.isfinite(before_logits).all() and torch.isfinite(after_logits).all()
        assert not torch.equal(after_logits, before_logits)
    finally:
        if runner is not None and runner.beam_execution is not None:
            runner.beam_execution.close()
            runner.beam_execution = None
        worker.shutdown()
