#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared Beam Search engine setup and primitive execution helpers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, cast

try:
    from . import _beam_common as common
except ImportError:
    if __package__:
        raise
    import _beam_common as common  # type: ignore[no-redef]


def prepare_prompt_token_ids(args: argparse.Namespace) -> list[int]:
    """Build the natural- or fixed-length prompt used by Beam entrypoints."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model.resolve()), trust_remote_code=True)
    prompt_token_ids = common.make_prompt(tokenizer, args.prompt, args.input_len)
    if args.input_len is None:
        # Reserve both SID boundary positions and all generated SID components.
        prompt_limit = args.max_model_len - args.generated_steps - 2
        if len(prompt_token_ids) > prompt_limit:
            raise ValueError(
                f"prompt has {len(prompt_token_ids)} tokens, but only {prompt_limit} fit "
                f"within --max-model-len {args.max_model_len} with the SID budget"
            )
    return prompt_token_ids


def beam_prefill_capacity(args: argparse.Namespace, prompt_tokens: int) -> int:
    """Return the Prefill capacity for one Beam batch."""
    if args.input_len is None:
        return args.batch_size * (prompt_tokens + 2)
    return args.batch_size * (args.input_len + 1)


def build_beam_config(
    args: argparse.Namespace, artifact_path: Path | None
) -> tuple[dict[str, object], int]:
    """Build the GR Beam configuration and its maximum candidate width."""
    is_npu = args.constraint_backend == "npu"
    force_eager = args.enforce_eager
    # Candidate width K is the per-row top-k; None means it follows the beam
    # width (the pre-decoupling behaviour).
    candidate_width = args.candidate_width if args.candidate_width is not None else args.beam_width
    candidate_widths = [args.beam_width] + [candidate_width] * (args.generated_steps - 1)
    max_candidates = max(candidate_widths)
    table_config = None
    if args.catalog is not None:
        if artifact_path is None:
            raise ValueError("artifact_path is required with --catalog")
        from vllm_gr.constraints.artifact_builder import build_single_trie_artifact

        artifact_digest, tokenizer_digest = build_single_trie_artifact(
            args.model.resolve(), args.catalog.resolve(), artifact_path
        )
        table_config = {
            "path": str(artifact_path.resolve()),
            "format": "constraint_table_v1",
            "backend": args.constraint_backend,
            "max_top_k": max_candidates,
            "digests": {"artifact": artifact_digest, "tokenizer": tokenizer_digest},
        }
    beam_config: dict[str, object] = {
        "beam_graph_enabled": not force_eager,
        "worker_decision": True,
        "beam_width": [args.beam_width] * args.generated_steps,
        "candidate_width": candidate_widths,
        "max_decode_steps": args.generated_steps,
        "constraint_mode": "table" if table_config is not None else "none",
        "constraint_table": table_config,
    }
    if getattr(args, "no_prefill_graph", False):
        beam_config["prefill_graph_enabled"] = False
    dynamic_widths = getattr(args, "dynamic_beam_widths", None)
    if is_npu:
        beam_config["decode_graph_batch_size"] = args.batch_size
        if dynamic_widths is not None and len(dynamic_widths) > 1:
            beam_config["decode_graph_widths"] = sorted(set(dynamic_widths[:-1]))
    else:
        beam_config["beam_batch_sizes"] = [args.batch_size]
    return beam_config, max_candidates


def build_beam_params(args: argparse.Namespace) -> Any:
    """Build request parameters shared by the Beam entrypoints."""
    from vllm_gr.sampling_params import BeamSearchParams

    return BeamSearchParams(
        beam_width=args.beam_width,
        dynamic_beam_widths=getattr(args, "dynamic_beam_widths", None),
        result_width=getattr(args, "result_width", None),
        # Public max_tokens includes the begin and end boundary positions.
        max_tokens=args.generated_steps + 2,
        temperature=0.0,
        ignore_eos=True,
        include_stop_str_in_output=True,
        begin_token=common.BEGIN_TOKEN,
        end_token=common.END_TOKEN,
        length_penalty=args.length_penalty,
    )


def make_request_prompts(
    prompt_token_ids: list[int], batch_size: int, *, prefix: str = "offline-beam-v1"
) -> list[Any]:
    """Replicate one prompt per request without sharing atomic Prefill pages."""
    from vllm.inputs import tokens_input

    return [
        tokens_input(
            list(prompt_token_ids),
            cache_salt=f"{prefix}-row-{request_index}",
        )
        for request_index in range(batch_size)
    ]


def run_engine(
    args: argparse.Namespace,
    artifact_path: Path | None,
    prompt_token_ids: list[int],
    prefill_capacity: int,
    execute: Callable[[Any, list[Any], Any], Any],
) -> tuple[Any, Any]:
    """Build the engine, prepare request prompts, and run one workload callback."""
    from vllm_gr.entrypoints.gr import GRLLM

    beam_config, max_candidates = build_beam_config(args, artifact_path)
    params = build_beam_params(args)
    force_eager = args.enforce_eager
    with GRLLM(
        model=str(args.model.resolve()),
        trust_remote_code=True,
        gr=beam_config,
        attention_config={"backend": "CUSTOM"},
        max_model_len=args.max_model_len,
        # The V1 input processor appends the begin token to every prompt, so a
        # B-wide Prefill schedules B * (input_len + 1) tokens, not B * input_len.
        max_num_batched_tokens=max(args.max_model_len, prefill_capacity),
        max_num_seqs=max(args.beam_width, args.batch_size),
        max_logprobs=max_candidates,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=force_eager,
        **common.profiler_engine_kwargs(args),
    ) as llm:
        request_prompts = make_request_prompts(prompt_token_ids, args.batch_size)
        return llm.get_tokenizer(), execute(llm, request_prompts, params)


def beam_search(llm: Any, prompts: list[Any], params: Any) -> list[Any]:
    """Run one Beam batch."""
    return cast(list[Any], llm.beam_search(prompts, params, output_mode="full"))


def print_beam_outputs(outputs: list[Any], args: argparse.Namespace, tokenizer: Any) -> None:
    """Print returned beams in the shared example format."""
    for request_index, output in enumerate(outputs):
        sequences = output.sequences
        print(f"request={request_index} returned_beams={len(sequences)}")
        for rank, sequence in enumerate(sequences[: args.print_beams]):
            token_ids = [int(token) for token in sequence.tokens]
            beam_token_ids = token_ids[-(args.generated_steps + 2) :]
            print(
                json.dumps(
                    {
                        "request": request_index,
                        "rank": rank,
                        "cumulative_logprob": float(sequence.cum_logprob),
                        "finish_reason": sequence.finish_reason,
                        "stop_reason": sequence.stop_reason,
                        "beam_token_ids": beam_token_ids,
                        "beam_tokens": tokenizer.convert_ids_to_tokens(beam_token_ids),
                    },
                    ensure_ascii=False,
                )
            )


def print_npu_graph_stats(
    llm: Any, args: argparse.Namespace, benchmark: dict[str, Any] | None = None
) -> None:
    """Report NPU graph counters; eager fallback is a valid run outcome."""
    if args.constraint_backend != "npu" or args.enforce_eager:
        return
    stats = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
    print(json.dumps({"npu_beam_graph": stats}, ensure_ascii=False, sort_keys=True))
    if benchmark is not None:
        benchmark["npu_beam_graph"] = stats
