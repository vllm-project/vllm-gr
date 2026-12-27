# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Real Qwen3.5 dense and MoE text decoders through CUDA V2 and the public Beam API."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import pytest

from tests.helpers.qwen35_kv import qwen35_model_config

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]


def _run(model_env: str, width: int) -> None:
    import torch
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionImpl
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    gdn = QwenGatedDeltaNetAttention._forward_core
    seen: set[str] = set()

    def observe(layer: Any, *args: Any, **kwargs: Any) -> Any:
        # The native GDN warmup path also runs the layer but has no metadata.
        metadata = get_forward_context().attn_metadata[layer.prefix]
        assert metadata.num_prefills == 1 and metadata.num_decodes == 0
        seen.add(layer.prefix)
        return gdn(layer, *args, **kwargs)

    params = BeamSearchParams(
        beam_width=width, max_tokens=1, temperature=1.0, ignore_eos=True, length_penalty=1.0
    )
    with GRLLM(
        model=os.environ[model_env],
        language_model_only=True,
        dtype="bfloat16",
        mamba_ssm_cache_dtype="float32",
        enforce_eager=True,
        async_scheduling=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        disable_hybrid_kv_cache_manager=False,
        attention_config={"backend": "CUSTOM"},
        max_num_seqs=1,
        max_num_batched_tokens=512,
        max_model_len=512,
        kv_cache_memory_bytes=1024**3,
        gr=dict(
            beam_width=[width],
            candidate_width=[width],
            beam_batch_sizes=[1],
            max_decode_steps=1,
            constraint_mode="none",
            prefix_policy="off",
            prefill_graph_enabled=False,
            beam_graph_enabled=False,
            worker_decision=True,
        ),
    ) as llm:
        expected_model = qwen35_model_config(moe=model_env == "VLLM_GR_QWEN35_MOE_MODEL")
        layer_types = expected_model.hf_text_config.layer_types
        model_config = llm.llm_engine.model_config
        assert model_config.is_moe == expected_model.is_moe
        assert list(model_config.hf_text_config.layer_types) == layer_types
        short = [4, 5]
        with pytest.raises(ValueError, match="Decode steps"):
            llm.beam_search(
                [{"prompt_token_ids": short}],
                BeamSearchParams(beam_width=width, max_tokens=2, ignore_eos=True),
            )
        assert not llm.llm_engine.has_unfinished_requests()
        runs = []
        for ids in (short, list(range(128)), short):
            seen.clear()
            logits = []
            prefill = CudaStageHooksV2.prefill_logits

            def record(*args: Any, **kwargs: Any) -> Any:
                scores = prefill(*args, **kwargs)
                logits.append(scores.clone())
                return scores

            with (
                patch.object(QwenGatedDeltaNetAttention, "_forward_core", observe),
                patch.object(
                    CudaBeamAttentionImpl,
                    "forward",
                    autospec=True,
                    side_effect=CudaBeamAttentionImpl.forward,
                ) as full_attention,
                patch.object(CudaStageHooksV2, "prefill_logits", record),
                patch.object(CudaStageHooksV2, "decode_logits", side_effect=AssertionError),
            ):
                (result,) = llm.beam_search(
                    [{"prompt_token_ids": ids}], params, output_mode="full", use_tqdm=False
                )
            assert len(seen) == layer_types.count("linear_attention")
            assert full_attention.call_count == layer_types.count("full_attention")
            assert not llm.llm_engine.has_unfinished_requests()
            seqs = result.sequences
            assert all(s.tokens[:-1] == ids and s.finish_reason == "length" for s in seqs)
            tokens = [s.tokens[-1] for s in seqs]
            scores = [s.cum_logprob for s in seqs]
            assert len(tokens) == len(set(tokens)) == width
            (row,) = logits
            logprobs = row[0].float().log_softmax(-1)
            # Compare scores at the selected IDs and ranks, allowing tied logits.
            expected = logprobs.topk(width).values
            assert torch.equal(logprobs[tokens], expected)
            assert scores == pytest.approx(expected.tolist(), abs=1e-5)
            runs.append((tokens, scores))
        assert runs[0] == runs[-1]


@pytest.mark.parametrize(  # type: ignore[misc]
    "model_env",
    [
        pytest.param("VLLM_GR_QWEN35_MODEL", id="0.8B"),
        pytest.param("VLLM_GR_QWEN35_MOE_MODEL", id="35B-A3B"),
    ],
)
@pytest.mark.parametrize("width", [1, 4, 20])  # type: ignore[misc]
@pytest.mark.timeout(600)  # type: ignore[misc]
def test_qwen35_hybrid_prefill(model_env: str, width: int) -> None:
    if not os.environ.get(model_env):
        pytest.skip(f"Set {model_env} to the local Qwen3.5 checkpoint")
    # Isolate distributed state and install observers in the same process as the Worker.
    subprocess.run(
        [sys.executable, "-m", "tests.e2e.test_qwen35_hybrid_prefill_gpu", model_env, str(width)],
        env={**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        check=True,
        timeout=540,
    )


if __name__ == "__main__":
    _run(sys.argv[1], int(sys.argv[2]))
