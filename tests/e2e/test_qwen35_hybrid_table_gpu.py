# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check Qwen3.5 FP32 Beam scores against a three-level SID table."""

from __future__ import annotations

import os
import subprocess
import sys
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from tests.e2e.test_qwen35_hybrid_prefill_gpu import _engine_args

if TYPE_CHECKING:
    import torch

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]

_MODEL_ENV = "VLLM_GR_QWEN35_MODEL"
_LEVEL_TOKENS = (range(15, 35), range(15, 19), range(19, 23))


def _table_reference(logits: list[torch.Tensor], width: int) -> list[tuple[tuple[int, ...], float]]:
    beams: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
    for step, (scores, allowed) in enumerate(zip(logits, _LEVEL_TOKENS, strict=True), start=1):
        assert scores.shape == (len(beams), 20)
        scores = scores.float().cpu()
        # Rank legal children by raw logit and table order before normalization can round ties.
        columns = [token - 15 for token in allowed]
        ranks = scores[:, columns].argsort(descending=True, stable=True)[:, :width]
        logprobs = scores.log_softmax(-1)  # Include all 20 projected tokens.
        children = []
        for i, (path, score) in enumerate(beams):
            # Add in FP32 before converting to Python floats for the stable global sort.
            cumulative = (logprobs[i] + score).tolist()
            for index in ranks[i].tolist():
                token = allowed[index]
                children.append((i, path + (token,), cumulative[token - 15]))
        # Equal cumulative scores retain parent order, then per-parent candidate rank.
        selected = sorted(children, key=lambda child: -child[2])[:width]
        if step < len(_LEVEL_TOKENS):
            # The next forward groups rows by parent, keeping score order within each group.
            selected.sort(key=lambda child: child[0])
        beams = [(path, score) for _, path, score in selected]
    return beams


def _check_table(work: Path) -> None:
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm_gr.constraints.artifact import save_constraint_table_artifact
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.json_compiler import compile_relations_json
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    model = os.environ[_MODEL_ENV]
    tokenizer = AutoTokenizer.from_pretrained(model)
    config = AutoConfig.from_pretrained(model)
    vocab = getattr(config, "text_config", config).vocab_size
    triples = [tokenizer.convert_ids_to_tokens(list(t)) for t in product(*_LEVEL_TOKENS)]
    digest = compute_tokenizer_digest(tokenizer)
    table = ConstraintTableArtifactCompiler(tokenizer, vocab, tokenizer_digest=digest).compile(
        compile_relations_json(triples)
    )
    artifact = work / "table.safetensors"
    checksum = save_constraint_table_artifact(table, artifact)
    width = 4
    forward = LogitsProcessor.forward
    logits: list[torch.Tensor] = []

    def observe(*args: Any, **kwargs: Any) -> Any:
        result = forward(*args, **kwargs)
        assert result.dtype == torch.float32
        logits.append(result.detach().clone())
        return result

    params = BeamSearchParams(beam_width=width, max_tokens=3, temperature=1.0, ignore_eos=True)
    with GRLLM(
        **_engine_args(_MODEL_ENV),
        hf_overrides={"head_dtype": "float32"},
        attention_config={"backend": "CUSTOM"},
        gr=dict(
            constraint_mode="table",
            constraint_table=dict(
                backend="cuda",
                max_top_k=width,
                format="constraint_table_v1",
                path=str(artifact),
                digests={"artifact": checksum, "tokenizer": digest},
            ),
            beam_width=[width] * 3,
            candidate_width=[width] * 3,
            beam_batch_sizes=[1],
            max_decode_steps=3,
            prefix_policy="off",
            prefill_graph_enabled=False,
            beam_graph_enabled=False,
            worker_decision=True,
            dense_prefill="off",
        ),
    ) as llm:
        with patch.object(LogitsProcessor, "forward", observe):
            (output,) = llm.beam_search(
                [{"prompt_token_ids": [4, 5]}], params, output_mode="full", use_tqdm=False
            )

    beams = _table_reference(logits, width)
    assert [tuple(s.tokens[-3:]) for s in output.sequences] == [path for path, _ in beams]
    assert [s.cum_logprob for s in output.sequences] == pytest.approx(
        [score for _, score in beams], abs=1e-5
    )


@pytest.mark.timeout(900)  # type: ignore[misc]
def test_qwen35_hybrid_fp32_table(tmp_path: Path) -> None:
    if not os.environ.get(_MODEL_ENV):
        pytest.skip(f"Set {_MODEL_ENV} to the local Qwen3.5 checkpoint")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Qwen3.5 hybrid Beam requires CUDA")
    # Observe the Worker's projection in the same process as the engine.
    subprocess.run(
        [sys.executable, "-m", "tests.e2e.test_qwen35_hybrid_table_gpu", str(tmp_path)],
        env={**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        check=True,
        timeout=840,
    )


if __name__ == "__main__":
    _check_table(Path(sys.argv[1]))
