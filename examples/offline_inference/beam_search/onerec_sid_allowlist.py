#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare static multi-Trie and per-request constraints on a local OneRec model."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

from transformers import AutoConfig, AutoTokenizer
from vllm.inputs import tokens_input

from vllm_gr.constraints.artifact import save_constraint_table_artifact
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.sid_allowlist import Sid
from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
from vllm_gr.entrypoints.gr import GRLLM
from vllm_gr.sampling_params import BeamSearchParams

WIDTH = 8
BEGIN = "<|sid_begin|>"
END = "<|sid_end|>"


def catalogs() -> list[list[Sid]]:
    # A shared (a, b) can never have the same terminal in two requests.
    return [
        [(i % 8, (i // 8) % 8, 4 * (i // 64) + root) for i in range(size)]
        for root, size in enumerate((32, 64, 128, 256))
    ]


def engine(
    model: Path,
    path: Path,
    roots: list[list[Sid]],
    *,
    decode_graph: bool = False,
    max_batch: int = 4,
) -> GRLLM:
    return GRLLM(
        **engine_options(model, path, roots, decode_graph=decode_graph, max_batch=max_batch)
    )


def engine_options(
    model: Path,
    path: Path,
    roots: list[list[Sid]],
    *,
    decode_graph: bool = False,
    max_batch: int = 4,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model)
    digest = compute_tokenizer_digest(tokenizer)
    compiler = ConstraintTableArtifactCompiler(
        tokenizer, AutoConfig.from_pretrained(model).vocab_size, tokenizer_digest=digest
    )
    docs = [
        compile_relations_json([(f"<s_a_{a}>", f"<s_b_{b}>", f"<s_c_{c}>") for a, b, c in group])
        for group in roots
    ]
    # Provision all OneRec component IDs without enumerating allowed combinations.
    docs.append(compile_relations_json([("<s_a_0>", "<s_b_0>", "<s_c_8191>")]))
    artifact = save_constraint_table_artifact(compiler.compile_tries(docs), path)
    return dict(
        model=str(model),
        worker_extension_cls="vllm_gr.constraints.async_sid.PackedSIDWorkerExtension",
        gr={
            "beam_graph_enabled": decode_graph,
            "prefill_graph_enabled": False,
            "head_slice": 0,
            "beam_batch_sizes": sorted({1, 2, 4, max_batch}),
            "worker_decision": True,
            "beam_width": [WIDTH] * 3,
            "candidate_width": [WIDTH] * 3,
            "max_decode_steps": 3,
            "constraint_mode": "table",
            "constraint_table": {
                "path": str(path),
                "format": "constraint_table_v2",
                "backend": "cuda",
                "max_top_k": WIDTH,
                "digests": {"artifact": artifact, "tokenizer": digest},
            },
        },
        attention_config={"backend": "CUSTOM"},
        compilation_config={"ir_enable_torch_wrap": False},
        async_scheduling=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=WIDTH,
        max_logprobs=WIDTH,
        kv_cache_memory_bytes=1024**3,
        dtype="float16",
        seed=17,
        enforce_eager=not decode_graph,
    )


def params() -> BeamSearchParams:
    return BeamSearchParams(
        beam_width=WIDTH,
        max_tokens=5,
        temperature=0.0,
        ignore_eos=True,
        include_stop_str_in_output=True,
        begin_token=BEGIN,
        end_token=END,
    )


def prompts() -> list[Any]:
    return [
        tokens_input(list(range(start, start + length)))
        for start, length in zip((100, 200, 300, 400), (31, 63, 47, 95), strict=True)
    ]


def materialize(outputs: list[Any]) -> list[list[tuple[list[int], float, str]]]:
    return [
        [(list(seq.tokens), float(seq.cum_logprob), seq.text) for seq in output.sequences]
        for output in outputs
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    groups = catalogs()
    with (
        tempfile.TemporaryDirectory() as work,
        engine(
            args.model.resolve(), Path(work) / "static.safetensors", groups, decode_graph=True
        ) as llm,
    ):
        inputs, settings = prompts(), params()
        reference = llm.beam_search(inputs, settings, trie_ids=[0, 1, 2, 3])
        dynamic = llm.beam_search(inputs, settings, allowed_sids=groups)
        assert materialize(dynamic) == materialize(reference)
        print("All four ranked lists match the precompiled catalogs.")
        fresh = [[(8191, 777, 4000 + i)] for i in range(4)]
        results = llm.beam_search(inputs, settings, allowed_sids=fresh)
        for i, output in enumerate(results):
            assert len(output.sequences) == 1
            text = output.sequences[0].text
            expected = f"<s_a_8191><s_b_777><s_c_{4000 + i}>"
            assert expected in text
            print(i, expected)


if __name__ == "__main__":
    main()
