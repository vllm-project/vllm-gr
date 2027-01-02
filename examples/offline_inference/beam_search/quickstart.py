#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run offline OneRec Beam Search with the prompt at its natural length."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

BEGIN_TOKEN = "<|sid_begin|>"
END_TOKEN = "<|sid_end|>"
DEFAULT_PROMPT = "Recommend the next video."
MAX_CONSTRAINT_CANDIDATE_WIDTH = 256

os.environ.setdefault("USE_TF", "0")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--constraint-backend", choices=("cuda", "npu"), default="cuda")
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable graph capture on any device (diagnostic reference; usually slower)",
    )
    parser.add_argument("--no-prefill-graph", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--beam-width", type=int, default=128)
    parser.add_argument("--candidate-width", type=int)
    parser.add_argument("--generated-steps", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--print-beams", type=int, default=5)
    parser.add_argument("--stats", action="store_true", help="Print Beam graph counters")
    args = parser.parse_args()

    for path in (args.model, args.prompt):
        if path is not None and not path.exists():
            raise FileNotFoundError(path)
    if args.catalog is not None and not args.catalog.exists():
        if args.constraint_backend == "npu":
            raise FileNotFoundError(
                f"Constraint triples JSON not found: {args.catalog}. "
                "video_constraint_triples.json is generated from your catalog or dataset; "
                "it is not bundled with the repository. "
                "See examples/offline_inference/beam_search/README.md "
                "(Prepare the OneRec video task catalog) for download and generation "
                "commands, or use tools/constraints/build_constraint_triples.py "
                "with your own SID catalog. Pass the generated JSON with --catalog. "
                "The request has not started; it will not fall back to unconstrained Beam."
            )
        raise FileNotFoundError(args.catalog)
    if (
        args.batch_size <= 0
        or args.max_model_len <= 0
        or args.beam_width <= 0
        or args.print_beams <= 0
        or (args.candidate_width is not None and args.candidate_width <= 0)
    ):
        parser.error(
            "--batch-size, --max-model-len, --beam-width, --candidate-width, "
            "and --print-beams must be positive"
        )
    if args.catalog is not None:
        if args.generated_steps != 3:
            parser.error("constrained Beam requires --generated-steps 3")
        candidate_width = (
            args.candidate_width if args.candidate_width is not None else args.beam_width
        )
        if max(args.beam_width, candidate_width) > MAX_CONSTRAINT_CANDIDATE_WIDTH:
            parser.error(
                "--catalog requires --beam-width and --candidate-width <= "
                f"{MAX_CONSTRAINT_CANDIDATE_WIDTH} (constraint_table max_top_k limit)"
            )
    return args


def main() -> None:
    args = _parse_args()
    from transformers import AutoTokenizer
    from vllm.inputs import tokens_input

    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    tokenizer = AutoTokenizer.from_pretrained(str(args.model.resolve()), trust_remote_code=True)
    if args.prompt is None:
        text = DEFAULT_PROMPT
    else:
        with args.prompt.open(encoding="utf-8", newline="") as prompt_file:
            text = prompt_file.read()
    prompt_token_ids = [int(token) for token in tokenizer.encode(text, add_special_tokens=False)]
    steps = args.generated_steps
    prompt_limit = args.max_model_len - steps - 2
    if len(prompt_token_ids) > prompt_limit:
        raise ValueError(
            f"prompt has {len(prompt_token_ids)} tokens, but only {prompt_limit} fit "
            f"within --max-model-len {args.max_model_len} with the SID budget"
        )

    width = args.beam_width
    candidate = args.candidate_width if args.candidate_width is not None else width
    candidate_widths = [width] + [candidate] * (steps - 1)
    max_candidates = max(candidate_widths)
    is_npu = args.constraint_backend == "npu"
    force_eager = args.enforce_eager
    engine_kwargs = {} if is_npu else {"compilation_config": {"ir_enable_torch_wrap": False}}
    beam_config = {
        "beam_graph_enabled": not force_eager,
        "beam_batch_sizes": sorted({1, args.batch_size}),
        "worker_decision": True,
        "beam_width": [width] * steps,
        "candidate_width": candidate_widths,
        "max_decode_steps": steps,
        "constraint_mode": "none",
        "constraint_table": None,
    }
    if is_npu:
        beam_config["decode_graph_batch_size"] = args.batch_size
    if force_eager or args.no_prefill_graph:
        beam_config["prefill_graph_enabled"] = False

    with tempfile.TemporaryDirectory(prefix="vllm-gr-beam-v1-") as directory:
        if args.catalog is not None:
            from vllm_gr.constraints.artifact_builder import build_single_trie_artifact

            artifact_path = Path(directory).resolve() / "constraint_table.safetensors"
            artifact_digest, tokenizer_digest = build_single_trie_artifact(
                args.model.resolve(), args.catalog.resolve(), artifact_path
            )
            beam_config["constraint_mode"] = "table"
            beam_config["constraint_table"] = {
                "path": str(artifact_path.resolve()),
                "format": "constraint_table_v1",
                "backend": "platform" if is_npu else args.constraint_backend,
                "max_top_k": max_candidates,
                "digests": {"artifact": artifact_digest, "tokenizer": tokenizer_digest},
            }
        params = BeamSearchParams(
            beam_width=args.beam_width,
            max_tokens=steps + 2,
            temperature=0.0,
            ignore_eos=True,
            include_stop_str_in_output=True,
            begin_token=BEGIN_TOKEN,
            end_token=END_TOKEN,
        )
        capacity = args.batch_size * (len(prompt_token_ids) + 2)
        with GRLLM(
            model=str(args.model.resolve()),
            trust_remote_code=True,
            gr=beam_config,
            attention_config={"backend": "CUSTOM"},
            max_model_len=args.max_model_len,
            max_num_batched_tokens=max(args.max_model_len, capacity),
            max_num_seqs=max(args.beam_width, args.batch_size),
            max_logprobs=max_candidates,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=force_eager,
            **engine_kwargs,
        ) as llm:
            prompts = [
                tokens_input(list(prompt_token_ids), cache_salt=f"offline-beam-v1-row-{index}")
                for index in range(args.batch_size)
            ]
            outputs = llm.beam_search(prompts, params, output_mode="full")
            output_tokenizer = llm.get_tokenizer()
            for request_index, output in enumerate(outputs):
                sequences = output.sequences
                print(f"request={request_index} returned_beams={len(sequences)}")
                for rank, sequence in enumerate(sequences[: args.print_beams]):
                    token_ids = [int(token) for token in sequence.tokens]
                    beam_token_ids = token_ids[-(steps + 2) :]
                    print(
                        json.dumps(
                            {
                                "request": request_index,
                                "rank": rank,
                                "cumulative_logprob": float(sequence.cum_logprob),
                                "finish_reason": sequence.finish_reason,
                                "stop_reason": sequence.stop_reason,
                                "beam_token_ids": beam_token_ids,
                                "beam_tokens": output_tokenizer.convert_ids_to_tokens(
                                    beam_token_ids
                                ),
                            },
                            ensure_ascii=False,
                        )
                    )
            if args.stats:
                stats = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
                print(json.dumps({"beam_graph": stats}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
