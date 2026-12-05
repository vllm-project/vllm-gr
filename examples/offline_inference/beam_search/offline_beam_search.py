#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run offline OneRec Beam Search, with an optional Constraint Table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

try:
    from . import _beam_common as common
    from ._beam_common import (
        BEGIN_TOKEN,
        DEFAULT_PROMPT,
        END_TOKEN,
        isolate_prompts,
        make_prompt,
        parse_args,
        profiler_engine_kwargs,
    )
    from ._beam_runner import (
        BeamExecutionResult,
        benchmark_beam_search,
        benchmark_beam_search_with_report,
        execute_beam_batch,
        execute_beam_batch_with_report,
        run,
        run_beam_search,
        run_beam_search_with_report,
        run_entry,
    )
    from .thinking import single_thinking_token
except ImportError:
    if __package__:
        raise
    import _beam_common as common  # type: ignore[no-redef]
    from _beam_common import (  # type: ignore[no-redef]
        BEGIN_TOKEN,
        DEFAULT_PROMPT,
        END_TOKEN,
        isolate_prompts,
        make_prompt,
        parse_args,
        profiler_engine_kwargs,
    )
    from _beam_runner import (  # type: ignore[no-redef]
        BeamExecutionResult,
        benchmark_beam_search,
        benchmark_beam_search_with_report,
        execute_beam_batch,
        execute_beam_batch_with_report,
        run,
        run_beam_search,
        run_beam_search_with_report,
        run_entry,
    )
    from thinking import single_thinking_token  # type: ignore[no-redef]

__all__ = [
    "BEGIN_TOKEN",
    "BeamExecutionResult",
    "DEFAULT_PROMPT",
    "END_TOKEN",
    "benchmark_beam_search",
    "benchmark_beam_search_with_report",
    "execute_beam_batch",
    "execute_beam_batch_with_report",
    "isolate_prompts",
    "main",
    "make_cot_prompt",
    "make_prompt",
    "make_thinking_prompt",
    "parse_args",
    "profiler_engine_kwargs",
    "run",
    "run_beam_search",
    "run_beam_search_with_report",
    "run_entry",
    "run_thinking",
    "single_thinking_token",
]


def make_cot_prompt(tokenizer: Any, path: Path) -> list[int]:
    """Build a CoT prompt, importing the optional prompt helpers on demand."""
    try:
        from .cot import make_cot_prompt as build
    except ImportError:
        if __package__:
            raise
        from cot import make_cot_prompt as build  # type: ignore[no-redef]
    return build(tokenizer, path)


def make_thinking_prompt(tokenizer: Any, path: Path) -> list[int]:
    """Build a thinking prompt, importing the optional helpers on demand."""
    try:
        from .thinking import make_thinking_prompt as build
    except ImportError:
        if __package__:
            raise
        from thinking import make_thinking_prompt as build  # type: ignore[no-redef]
    return build(tokenizer, path)


def run_thinking(args: argparse.Namespace) -> None:
    """Run ordinary thinking, importing the optional helper on demand."""
    try:
        from .thinking import run_thinking as execute
    except ImportError:
        if __package__:
            raise
        from thinking import run_thinking as execute  # type: ignore[no-redef]
    execute(args)


def main(*, quickstart: bool = False, mode: common.Mode = "full") -> None:
    args = common.prepare_args(mode=mode, quickstart=quickstart, description=__doc__)
    if args.enable_thinking:
        if getattr(args, "catalog", None) is not None:
            print("--catalog is ignored in --enable-thinking mode", file=sys.stderr)
        run_thinking(args)
        return
    run_entry(args)


if __name__ == "__main__":
    main()
