# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Real, text-only Qwen3.5-0.8B through CUDA V2 and the public Beam API."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]


def _options(model: str, width: int) -> dict[str, Any]:
    return dict(
        model=model,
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
            max_decode_steps=8,
            constraint_mode="none",
            prefix_policy="off",
            prefill_graph_enabled=False,
            beam_graph_enabled=False,
            worker_decision=True,
        ),
    )


def _run(model: str, width: int) -> None:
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
    with GRLLM(**_options(model, width)) as llm:
        short = [4, 5]
        with pytest.raises(ValueError, match="Decode steps"):
            llm.beam_search(
                [{"prompt_token_ids": short}],
                BeamSearchParams(beam_width=width, max_tokens=9, ignore_eos=True),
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
                ) as dense,
                patch.object(CudaStageHooksV2, "prefill_logits", record),
                patch.object(CudaStageHooksV2, "decode_logits", side_effect=AssertionError),
            ):
                (result,) = llm.beam_search(
                    [{"prompt_token_ids": ids}], params, output_mode="full", use_tqdm=False
                )
            assert len(seen) == 18 and dense.call_count == 6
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
        _check_replay(llm, width)


def _check_replay(llm: Any, width: int) -> None:
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.worker.cuda.onela_backend import OneLABatch

    # Cross the three-frame convolution window, then start afresh with
    # the original prompt. Check that the previous request left no history.
    runs = []
    for steps, ids in ((3, [4, 5]), (8, list(range(128))), (3, [4, 5])):
        params = BeamSearchParams(
            beam_width=width, max_tokens=steps, temperature=1.0, ignore_eos=True
        )
        with patch.object(
            OneLABatch, "finish", autospec=True, side_effect=OneLABatch.finish
        ) as finish:
            (result,) = llm.beam_search(
                [{"prompt_token_ids": ids}], params, output_mode="full", use_tqdm=False
            )
        assert finish.call_count == steps - 1
        assert not llm.llm_engine.has_unfinished_requests()
        assert all(
            s.tokens[:-steps] == ids and s.finish_reason == "length" for s in result.sequences
        )
        paths = [tuple(s.tokens[-steps:]) for s in result.sequences]
        scores = [s.cum_logprob for s in result.sequences]
        assert len(set(paths)) == len(paths) == width
        assert all(math.isfinite(x) and x <= 0 for x in scores)
        assert scores == sorted(scores, reverse=True)
        runs.append((paths, scores))
    assert runs[0] == runs[-1]


def _check_table(model: str, work: Path, *, dynamic: bool) -> None:
    """Build a real three-level table and rescore every legal child of the retained parents."""
    from itertools import product

    import torch
    from transformers import AutoConfig, AutoTokenizer
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm_gr.constraints.artifact import save_constraint_table_artifact
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.json_compiler import compile_relations_json
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    tokenizer = AutoTokenizer.from_pretrained(model)
    vocab = AutoConfig.from_pretrained(model).text_config.vocab_size
    values = (range(15, 35), range(15, 19), range(19, 23))
    triples = [tokenizer.convert_ids_to_tokens(list(t)) for t in product(*values)]
    digest = compute_tokenizer_digest(tokenizer)
    table = ConstraintTableArtifactCompiler(tokenizer, vocab, tokenizer_digest=digest).compile(
        compile_relations_json(triples)
    )
    artifact = work / "table.safetensors"
    checksum = save_constraint_table_artifact(table, artifact)
    widths = [20, 8, 16] if dynamic else [4, 4, 4]
    width = widths[0]
    options = _options(model, width)
    options["gr"].update(
        constraint_mode="table",
        constraint_table=dict(
            backend="cuda",
            max_top_k=width,
            format="constraint_table_v1",
            path=str(artifact),
            digests={"artifact": checksum, "tokenizer": digest},
        ),
        beam_width=widths,
        candidate_width=[width, 4, 4],
        max_decode_steps=3,
    )
    forward = LogitsProcessor.forward
    logits: list[torch.Tensor] = []

    def observe(*args: Any, **kwargs: Any) -> Any:
        result = forward(*args, **kwargs)
        assert result.dtype == torch.float32
        logits.append(result.detach().clone())
        return result

    params = BeamSearchParams(beam_width=width, max_tokens=3, temperature=1.0, ignore_eos=True)
    with GRLLM(**options, hf_overrides={"head_dtype": "float32"}) as llm:
        with patch.object(LogitsProcessor, "forward", observe):
            (output,) = llm.beam_search(
                [{"prompt_token_ids": [4, 5]}], params, output_mode="full", use_tqdm=False
            )
    # The normalizer spans the whole [15, 35) projection window at each step.
    beams: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
    for stage, (scores, allowed, keep) in enumerate(zip(logits, values, widths, strict=True)):
        assert scores.shape == (len(beams), 20)
        logprobs = scores.log_softmax(-1).tolist()
        children = [
            (path + (token,), score + logprobs[i][token - 15])
            for i, (path, score) in enumerate(beams)
            for token in allowed
        ]
        selected = sorted(children, key=lambda x: -x[1])[:keep]
        if dynamic and stage < len(widths) - 1:
            # DynamicBeamState groups surviving siblings by their parent's
            # input row for the next KV gather. Final results use score order.
            parent_rows = {path: row for row, (path, _) in enumerate(beams)}
            selected.sort(key=lambda item: parent_rows[item[0][:-1]])
        beams = selected
    assert [tuple(s.tokens[-3:]) for s in output.sequences] == [path for path, _ in beams]
    assert [s.cum_logprob for s in output.sequences] == pytest.approx(
        [score for _, score in beams], abs=1e-5
    )


@pytest.mark.parametrize(
    "width", [1, 4, 20, "table", "dynamic"], ids=["1", "4", "20", "fp32-table", "dynamic"]
)  # type: ignore[misc]
@pytest.mark.timeout(600)  # type: ignore[misc]
def test_qwen35_hybrid_prefill(width: int | str) -> None:
    model = os.environ.get("VLLM_GR_QWEN35_MODEL", "")
    if not model:
        pytest.skip("Set VLLM_GR_QWEN35_MODEL to the local Qwen3.5-0.8B checkpoint")
    # Isolate distributed state and install observers in the same process as the Worker.
    subprocess.run(
        [sys.executable, "-m", "tests.e2e.test_qwen35_hybrid_prefill_gpu", model, str(width)],
        env={**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        check=True,
        timeout=540,
    )


if __name__ == "__main__":
    if sys.argv[2] in ("table", "dynamic"):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            _check_table(sys.argv[1], Path(directory), dynamic=sys.argv[2] == "dynamic")
    else:
        _run(sys.argv[1], int(sys.argv[2]))
