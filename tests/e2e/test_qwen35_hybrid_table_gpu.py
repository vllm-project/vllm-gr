# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check Qwen3.5 FP32 Beam scores against a three-level SID table."""

from __future__ import annotations

import os
import subprocess
import sys
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.e2e.test_qwen35_hybrid_prefill_gpu import _engine_args
from tests.helpers.beam_decode_replay import check_decode_replay, record_decode_graphs

if TYPE_CHECKING:
    import torch

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]

_LEVEL_TOKENS = (range(15, 35), range(15, 19), range(19, 23))


def _table_reference(
    logits: list[torch.Tensor], widths: tuple[int, ...], candidates: tuple[int, ...]
) -> list[tuple[tuple[int, ...], float]]:
    import torch

    beams: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
    stages = zip(logits, _LEVEL_TOKENS, widths, candidates, strict=True)
    for step, (scores, allowed, width, top_k) in enumerate(stages, start=1):
        assert scores.shape == (len(beams), 20)
        assert scores.dtype == torch.float32
        scores = scores.cpu()
        # Rank legal children by raw logit and table order before normalization can round ties.
        columns = [token - 15 for token in allowed]
        ranks = scores[:, columns].argsort(descending=True, stable=True)[:, :top_k]
        logprobs = scores.log_softmax(-1)  # Include all 20 projected tokens.
        children = []
        for i, (path, score) in enumerate(beams):
            # Add in FP32 before converting to Python floats for the stable global sort.
            cumulative = (logprobs[i] + score).tolist()
            for index in ranks[i].tolist():
                token = allowed[index]
                children.append((i, path + (token,), cumulative[token - 15]))
        # The fixed selector breaks ties by parent, then per-parent rank.
        selected = sorted(children, key=lambda child: -child[2])[:width]
        if step < len(_LEVEL_TOKENS):
            # The next forward groups rows by parent, keeping score order within each group.
            selected.sort(key=lambda child: child[0])
        beams = [(path, score) for _, path, score in selected]
    return beams


def _check_table(work: Path, model_env: str, graph: bool) -> None:
    from transformers import AutoConfig, AutoTokenizer

    from vllm_gr.constraints.artifact import save_constraint_table_artifact
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.json_compiler import compile_relations_json
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    model = os.environ[model_env]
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
    prompts = ([4, 5], [7], [9, 8, 7], [6, 5, 4, 3])
    mixed = tuple(
        list(range(start, start + length))
        for start, length in ((1000, 577), (2000, 2), (3000, 128), (4000, 31))
    )
    args = _engine_args(model_env)
    args["max_num_seqs"] = len(prompts)
    if graph:
        args.update(enforce_eager=False, compilation_config={"mode": 0, "cudagraph_mode": "NONE"})
    with (
        record_decode_graphs() as graphs,
        GRLLM(
            **args,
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
                beam_batch_sizes=[1, 2, 4],
                max_decode_steps=3,
                prefix_policy="off",
                prefill_graph_enabled=False,
                beam_graph_enabled=graph,
                decode_graph_widths=[2],
                worker_decision=True,
                dense_prefill="off",
            ),
        ) as llm,
    ):
        shapes = {(b, w, 0) for b in (1, 2, 4) for w in (2, width)}
        assert set(graphs) == (shapes if graph else set())
        # Batching the two-token prompt with the 577-token prompt can change SID
        # rankings. Check every prompt against the logits from its own batch.
        mixed_batches = [
            mixed[start : start + size]
            for size in (1, 2, 4)
            for start in range(0, len(mixed), size)
        ]

        def check(batch: tuple[list[int], ...], params: BeamSearchParams) -> None:
            size = len(batch)
            widths = tuple(params.dynamic_beam_widths or [width] * 3)
            candidates = tuple(params.per_parent_beam_widths or [width] * 3)
            with check_decode_replay(size, widths, params.max_tokens, graphs) as logits:
                outputs = llm.beam_search(
                    [{"prompt_token_ids": ids} for ids in batch],
                    params,
                    output_mode="full",
                    use_tqdm=False,
                )
            # Prefill has one row per prompt. Decode has one row per beam.
            steps = [scores.unflatten(0, (size, -1)) for scores in logits]
            assert len(outputs) == size
            for i, output in enumerate(outputs):
                beams = _table_reference([step[i] for step in steps], widths, candidates)
                beams = beams[: params.result_width]
                assert [tuple(s.tokens) for s in output.sequences] == [
                    (*batch[i], *path) for path, _ in beams
                ]
                for sequence in output.sequences:
                    assert sequence.text == tokenizer.decode(
                        sequence.tokens, skip_special_tokens=False
                    )
                assert [s.cum_logprob for s in output.sequences] == pytest.approx(
                    [score for _, score in beams], abs=1e-5
                )

        fixed = BeamSearchParams(beam_width=width, max_tokens=3, temperature=1.0, ignore_eos=True)
        for batch in (prompts[:1], prompts, prompts[:2], *mixed_batches):
            check(batch, fixed)
        check(
            mixed,
            BeamSearchParams(
                beam_width=width,
                max_tokens=3,
                temperature=1.0,
                ignore_eos=True,
                dynamic_beam_widths=[4, 2, 4],
                per_parent_beam_widths=[4, 2, 2],
                result_width=3,
            ),
        )


@pytest.mark.parametrize(  # type: ignore[misc]
    "model_env", ["VLLM_GR_QWEN35_MODEL", "VLLM_GR_QWEN35_MOE_MODEL"]
)
@pytest.mark.parametrize("graph", [False, True])  # type: ignore[misc]
@pytest.mark.timeout(900)  # type: ignore[misc]
def test_qwen35_hybrid_fp32_table(tmp_path: Path, model_env: str, graph: bool) -> None:
    if not os.environ.get(model_env):
        pytest.skip(f"Set {model_env} to the local Qwen3.5 checkpoint")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Qwen3.5 hybrid Beam requires CUDA")
    # Observe the Worker's projection in the same process as the engine.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.e2e.test_qwen35_hybrid_table_gpu",
            str(tmp_path),
            model_env,
            str(int(graph)),
        ],
        env={**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        check=True,
        timeout=840,
    )


if __name__ == "__main__":
    _check_table(Path(sys.argv[1]), sys.argv[2], bool(int(sys.argv[3])))
