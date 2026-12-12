#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run offline OneRec Beam Search with the complete advanced flag surface."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

try:
    from . import _beam_common as common
    from . import _beam_runner
    from ._beam_common import (
        BEGIN_TOKEN,
        DEFAULT_PROMPT,
        END_TOKEN,
        isolate_prompts,
        make_prompt,
        parse_args,
        prepare_args,
        profiler_engine_kwargs,
    )
except ImportError:
    if __package__:
        raise
    import _beam_common as common  # type: ignore[no-redef]
    import _beam_runner  # type: ignore[no-redef]
    from _beam_common import (  # type: ignore[no-redef]
        BEGIN_TOKEN,
        DEFAULT_PROMPT,
        END_TOKEN,
        isolate_prompts,
        make_prompt,
        parse_args,
        prepare_args,
        profiler_engine_kwargs,
    )

__all__ = [
    "BEGIN_TOKEN",
    "DEFAULT_PROMPT",
    "END_TOKEN",
    "isolate_prompts",
    "main",
    "make_prompt",
    "parse_args",
    "prepare_args",
    "profiler_engine_kwargs",
    "run",
    "run_entry",
]


def _execute_beam(llm: Any, args: argparse.Namespace, prompts: list[Any], params: Any) -> list[Any]:
    if getattr(args, "profile_dir", None) is None:
        outputs = _beam_runner.beam_search(llm, prompts, params)
        _beam_runner.print_npu_graph_stats(llm, args)
        return outputs

    for iteration in range(args.profile_warmup_runs):
        _beam_runner.beam_search(
            llm,
            isolate_prompts(prompts, f"profile-warmup-{iteration}"),
            params,
        )
    outputs: list[Any] = []
    llm.start_profile(
        f"offline_beam_v1_{'eager' if args.enforce_eager else 'graph'}"
        f"_b{args.batch_size}_w{args.beam_width}"
    )
    try:
        for iteration in range(args.profile_runs):
            outputs = _beam_runner.beam_search(
                llm,
                isolate_prompts(prompts, f"profile-{iteration}"),
                params,
            )
    finally:
        llm.stop_profile()
    _beam_runner.print_npu_graph_stats(llm, args)
    return outputs


def run(args: argparse.Namespace, artifact_path: Path | None = None) -> None:
    """Build the engine, execute advanced Beam Search, and print reports."""
    prompt_token_ids = _beam_runner.prepare_prompt_token_ids(args)
    capacity = _beam_runner.beam_prefill_capacity(args, len(prompt_token_ids))
    tokenizer, result = _beam_runner.run_engine(
        args,
        artifact_path,
        prompt_token_ids,
        capacity,
        lambda llm, prompts, params: _execute_beam(llm, args, prompts, params),
    )
    _beam_runner.print_beam_outputs(result, args, tokenizer)


def run_entry(args: argparse.Namespace) -> None:
    """Run the advanced entrypoint, owning the temporary Constraint Table."""
    if args.catalog is None:
        run(args)
        return
    with tempfile.TemporaryDirectory(prefix="vllm-gr-beam-v1-") as directory:
        artifact_path = Path(directory).resolve() / "constraint_table.safetensors"
        run(args, artifact_path)


def main() -> None:
    args = common.prepare_args(mode="full", description=__doc__)
    run_entry(args)


if __name__ == "__main__":
    main()
