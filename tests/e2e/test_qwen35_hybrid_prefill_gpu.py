# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare Qwen3.5 CUDA V2 Beam prefill with an independent native vLLM run."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from tests.helpers.qwen35_kv import qwen35_model_config

if TYPE_CHECKING:
    import torch

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]

_WIDTHS = (1, 4, 20)
_PROMPTS = ([4, 5], list(range(17)), list(range(128)), list(range(200)), [4, 5])


def _engine_args(model_env: str) -> dict[str, Any]:
    return dict(
        model=os.environ[model_env],
        language_model_only=True,
        dtype="bfloat16",
        mamba_ssm_cache_dtype="float32",
        enforce_eager=True,
        async_scheduling=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        disable_hybrid_kv_cache_manager=False,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        max_model_len=512,
        kv_cache_memory_bytes=1024**3,
        seed=0,
    )


def _run_native(model_env: str, path: Path) -> None:
    import torch
    from vllm import LLM, SamplingParams
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    # Use the public API in a fresh process with the GR plugin disabled.
    llm = LLM(**_engine_args(model_env), logprobs_mode="raw_logits", max_logprobs=-1)
    try:
        assert "vllm_gr.plugin" not in sys.modules
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        params = SamplingParams(
            max_tokens=1, temperature=0.0, ignore_eos=True, detokenize=False, logprobs=-1
        )
        rows = []
        for ids in _PROMPTS:
            (output,) = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
            (completion,) = output.outputs
            assert completion.logprobs is not None
            (raw,) = completion.logprobs
            assert len(raw) == vocab_size
            # vLLM returns a map keyed by token ID, in sampling order.
            rows.append(
                torch.tensor([raw[i].logprob for i in range(vocab_size)], dtype=torch.float32)
            )
        # Score the same stable token IDs with the native V2 sampler. CPU FP32
        # log_softmax can accumulate more than 1e-5 error over this vocabulary.
        logits = torch.stack(rows)
        winners = logits.argsort(dim=-1, descending=True, stable=True)[:, : max(_WIDTHS)]
        logprobs = compute_token_logprobs(logits.cuda(), winners.contiguous().cuda())
        torch.save((logits, logprobs.cpu()), path)
    finally:
        llm.llm_engine.engine_core.shutdown()


def _check_parity(
    native: torch.Tensor,
    native_logprobs: torch.Tensor,
    actual: torch.Tensor,
    width: int,
    tokens: list[int],
    scores: list[float],
) -> tuple[float, float]:
    import torch

    # Compare every logit before testing selection, including tokens outside Top-K.
    torch.testing.assert_close(actual.float().cpu(), native, rtol=0, atol=0)
    # Equal logits rank by ascending token ID, including ties across the cutoff.
    winners = native.argsort(descending=True, stable=True)[:width]
    assert tokens == winners.tolist(), (tokens, winners.tolist())
    actual_scores = torch.tensor(scores, dtype=torch.float64)
    expected = native_logprobs[:width].double()
    fp64 = native.double().log_softmax(-1)[winners]
    torch.testing.assert_close(actual_scores, expected, rtol=0, atol=1e-5)
    torch.testing.assert_close(actual_scores, fp64, rtol=0, atol=1e-5)
    return (actual_scores - expected).abs().max().item(), (actual_scores - fp64).abs().max().item()


def _run_gr(model_env: str, path: Path, width: int) -> None:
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
    reference, logprobs = torch.load(path, map_location="cpu", weights_only=True)
    with GRLLM(
        **_engine_args(model_env),
        attention_config={"backend": "CUSTOM"},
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
        with pytest.raises(ValueError, match="Decode steps"):
            llm.beam_search(
                [{"prompt_token_ids": _PROMPTS[0]}],
                BeamSearchParams(beam_width=width, max_tokens=2, ignore_eos=True),
            )
        assert not llm.llm_engine.has_unfinished_requests()
        runs = []
        errors = []
        for ids, native, expected in zip(_PROMPTS, reference, logprobs, strict=True):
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
            (row,) = logits
            (actual,) = row
            errors.append(_check_parity(native, expected, actual, width, tokens, scores))
            runs.append((tokens, scores))
        assert runs[0] == runs[-1]
        native_errors, fp64_errors = zip(*errors, strict=True)
        print(
            f"width={width} exact_logits={reference.numel()} exact_ids={width * len(runs)} "
            f"max_logprob_error_native={max(native_errors):.8g} "
            f"max_logprob_error_fp64={max(fp64_errors):.8g}"
        )


def _run_engine(model_env: str, path: Path, width: int | None = None) -> None:
    argv = [sys.executable, "-m", "tests.e2e.test_qwen35_hybrid_prefill_gpu", model_env, str(path)]
    env = {**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if width is None:
        env["VLLM_PLUGINS"] = ""
    else:
        argv.append(str(width))
    subprocess.run(argv, env=env, check=True, timeout=840)


@pytest.fixture(  # type: ignore[misc]
    scope="module",
    params=[
        pytest.param("VLLM_GR_QWEN35_MODEL", id="0.8B"),
        pytest.param("VLLM_GR_QWEN35_MOE_MODEL", id="35B-A3B"),
    ],
)
def native_logits(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, Path]:
    model_env = request.param
    if not os.environ.get(model_env):
        pytest.skip(f"Set {model_env} to the local Qwen3.5 checkpoint")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Qwen3.5 hybrid Beam requires CUDA")
    # Release the native model before any GR run and reuse its logits across widths.
    path = tmp_path_factory.mktemp("qwen35") / "native.pt"
    _run_engine(model_env, path)
    return model_env, path


@pytest.mark.parametrize("width", _WIDTHS)  # type: ignore[misc]
@pytest.mark.timeout(1800)  # type: ignore[misc]
def test_qwen35_hybrid_prefill(native_logits: tuple[str, Path], width: int) -> None:
    model_env, path = native_logits
    _run_engine(model_env, path, width)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        _run_native(sys.argv[1], Path(sys.argv[2]))
    else:
        _run_gr(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]))
