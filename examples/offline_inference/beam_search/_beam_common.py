#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared arguments and helpers for the offline Beam Search examples."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("USE_TF", "0")

BEGIN_TOKEN = "<|sid_begin|>"
END_TOKEN = "<|sid_end|>"
DEFAULT_PROMPT = "Recommend the next video."
MAX_CONSTRAINT_CANDIDATE_WIDTH = 256


Mode = Literal["full", "thinking", "cot", "benchmark"]


@dataclass(frozen=True)
class _ModeSpec:
    beam: bool
    thinking: bool
    cot: bool
    catalog_required: bool
    prompt_required: bool
    input_len: bool
    max_tokens: bool
    profile: bool
    repeat_required: bool


_MODE_SPECS: dict[Mode, _ModeSpec] = {
    "full": _ModeSpec(
        beam=True,
        thinking=False,
        cot=False,
        catalog_required=False,
        prompt_required=False,
        input_len=True,
        max_tokens=False,
        profile=True,
        repeat_required=False,
    ),
    "thinking": _ModeSpec(
        beam=False,
        thinking=True,
        cot=False,
        catalog_required=False,
        prompt_required=True,
        input_len=False,
        max_tokens=True,
        profile=True,
        repeat_required=False,
    ),
    "cot": _ModeSpec(
        beam=True,
        thinking=True,
        cot=True,
        catalog_required=True,
        prompt_required=True,
        input_len=False,
        max_tokens=False,
        profile=True,
        repeat_required=False,
    ),
    "benchmark": _ModeSpec(
        beam=True,
        thinking=False,
        cot=False,
        catalog_required=False,
        prompt_required=False,
        input_len=True,
        max_tokens=False,
        profile=False,
        repeat_required=True,
    ),
}
_MODES = frozenset(_MODE_SPECS)
_BEAM_MODES = frozenset(mode for mode, spec in _MODE_SPECS.items() if spec.beam)
_COT_MODES = frozenset(mode for mode, spec in _MODE_SPECS.items() if spec.cot)


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--constraint-backend",
        choices=("cuda", "npu"),
        default="cuda",
        help="Device backend for the example (CUDA or NPU)",
    )


def _add_prompt_arg(parser: argparse.ArgumentParser, *, required: bool) -> None:
    parser.add_argument(
        "--prompt",
        type=Path,
        required=required,
        help=(
            "UTF-8 prompt file (required for thinking modes)"
            if required
            else f'UTF-8 prompt file (default: "{DEFAULT_PROMPT}")'
        ),
    )


def _add_engine_args(parser: argparse.ArgumentParser, *, benchmark: bool = False) -> None:
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    if benchmark:
        parser.add_argument(
            "--execution",
            choices=("eager", "graph"),
            default="graph",
            help="Decode execution mode for the benchmark (default: graph)",
        )
    else:
        parser.add_argument(
            "--enforce-eager",
            action="store_true",
            help="Disable graph capture on any device (diagnostic reference; usually slower)",
        )


def _add_catalog_arg(parser: argparse.ArgumentParser, *, required: bool) -> None:
    parser.add_argument(
        "--catalog",
        type=Path,
        required=required,
        help=(
            "Constraint triples JSON (required for CoT)"
            if required
            else "Constraint triples JSON (default: full-vocabulary Beam Search)"
        ),
    )


def _add_beam_args(parser: argparse.ArgumentParser, *, include_input_len: bool = True) -> None:
    if include_input_len:
        parser.add_argument(
            "--input-len",
            type=int,
            default=1024,
            help="Fixed prompt length including the SID begin token",
        )
    parser.add_argument(
        "--generated-steps",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="Effective SID length; constrained Beam requires 3",
    )
    parser.add_argument("--beam-width", type=int, default=128)
    parser.add_argument(
        "--dynamic-beam-widths",
        help="NPU per-stage retained widths, e.g. 128,64,32 (beam-width remains capacity)",
    )
    parser.add_argument(
        "--result-width",
        type=int,
        help="NPU final sequence count; defaults to the last stage width",
    )
    parser.add_argument(
        "--candidate-width",
        type=int,
        help="Candidates per beam row; constrained runs require <= 256 (default: --beam-width)",
    )
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument(
        "--no-prefill-graph",
        action="store_true",
        help="Disable GR Prefill graph capture and replay",
    )
    parser.add_argument("--print-beams", type=int, default=5)


def _add_sampling_args(parser: argparse.ArgumentParser, *, include_max_tokens: bool) -> None:
    if include_max_tokens:
        parser.add_argument("--max-tokens", type=int, default=1024, help="Thinking output budget")
    parser.add_argument("--temperature", type=float, default=0.6, help="Thinking mode sampling")
    parser.add_argument("--top-p", type=float, default=0.95, help="Thinking mode sampling")
    parser.add_argument("--top-k", type=int, default=20, help="Thinking mode sampling")
    parser.add_argument("--seed", type=int, default=0, help="Thinking mode random seed")


def _add_cot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cot-max-tokens",
        type=int,
        default=1024,
        help="Thinking budget before Beam; default policy aborts if </think> is not reached",
    )
    parser.add_argument(
        "--cot-on-limit",
        choices=("error", "truncate"),
        default="error",
        help="On an exhausted CoT budget: fail, or explicitly close the span and continue",
    )


def _add_run_controls(
    parser: argparse.ArgumentParser,
    *,
    mode: Mode,
    include_profile: bool = True,
    include_measurement: bool = True,
    require_repeat: bool = False,
) -> None:
    if include_measurement:
        parser.add_argument(
            "--repeat",
            type=int,
            required=require_repeat,
            help="Benchmark this many batches without a profiler",
        )
        parser.add_argument(
            "--warmup-runs",
            type=int,
            default=3,
            help="Untimed warmup batches (requires --repeat)",
        )
        output_help = {
            "benchmark": "Save the benchmark report; requires --repeat",
            "thinking": "Save thinking output and timings",
            "cot": "Save the CoT report, including benchmark data when --repeat is set",
        }[mode]
        parser.add_argument("--output-json", type=Path, help=output_help)
    if include_profile:
        parser.add_argument(
            "--profile-dir",
            type=Path,
            help="Save Worker profiler traces; exclude engine startup and output printing",
        )
        parser.add_argument(
            "--profile-warmup-runs",
            type=int,
            default=1,
            help="Unprofiled warmup batches before collection (requires --profile-dir)",
        )
        parser.add_argument(
            "--profile-runs",
            type=int,
            default=1,
            help="Complete batches to profile; print only the last result (requires --profile-dir)",
        )


def _build_parser(*, mode: Mode, description: str | None) -> argparse.ArgumentParser:
    spec = _MODE_SPECS[mode]
    parser = argparse.ArgumentParser(description=description or __doc__)
    _add_model_args(parser)
    _add_prompt_arg(parser, required=spec.prompt_required)
    _add_engine_args(parser, benchmark=mode == "benchmark")
    if spec.beam:
        _add_catalog_arg(parser, required=spec.catalog_required)
        _add_beam_args(parser, include_input_len=spec.input_len)
    if spec.thinking:
        _add_sampling_args(parser, include_max_tokens=spec.max_tokens)
    if spec.cot:
        _add_cot_args(parser)
    include_measurement = mode in ("benchmark", "thinking", "cot")
    _add_run_controls(
        parser,
        mode=mode,
        include_profile=spec.profile,
        include_measurement=include_measurement,
        require_repeat=spec.repeat_required,
    )
    return parser


def _validate_cot_flags(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.cot_max_tokens <= 0:
        parser.error("--cot-max-tokens must be positive")


def _validate_beam_catalog(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.catalog is None:
        return
    if args.generated_steps != 3:
        parser.error(
            "constrained Beam requires --generated-steps 3 to match constraint_table_v1 depth"
        )
    candidate_width = args.candidate_width if args.candidate_width is not None else args.beam_width
    if max(args.beam_width, candidate_width) > MAX_CONSTRAINT_CANDIDATE_WIDTH:
        parser.error(
            "--catalog requires --beam-width and --candidate-width <= "
            f"{MAX_CONSTRAINT_CANDIDATE_WIDTH} (constraint_table max_top_k limit)"
        )


def _validate_thinking_sampling(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.max_model_len <= 0:
        parser.error("--max-model-len must be positive")
    if getattr(args, "max_tokens", 1) <= 0:
        parser.error("--max-tokens must be positive")
    if not 0.0 <= args.temperature <= 2.0 or not 0.0 < args.top_p <= 1.0:
        parser.error("--temperature must be in [0, 2] and --top-p in (0, 1]")
    if args.top_k < -1:
        parser.error("--top-k must be -1, 0, or positive")


def _validate_dynamic_beam(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.dynamic_beam_widths is not None:
        try:
            widths = [int(value.strip()) for value in args.dynamic_beam_widths.split(",")]
        except ValueError:
            parser.error("--dynamic-beam-widths must contain comma-separated integers")
        if len(widths) != args.generated_steps or any(
            not 1 <= width <= args.beam_width for width in widths
        ):
            parser.error(
                "--dynamic-beam-widths needs one width per generated step, each in [1, beam-width]"
            )
        args.dynamic_beam_widths = widths
    if args.dynamic_beam_widths is not None or args.result_width is not None:
        if args.constraint_backend != "npu":
            parser.error("dynamic-beam-widths and result-width currently require the NPU backend")
        final_width = (
            args.dynamic_beam_widths[-1]
            if args.dynamic_beam_widths is not None
            else args.beam_width
        )
        if args.result_width is not None and not 1 <= args.result_width <= final_width:
            parser.error("--result-width must be in [1, last-stage-width]")


def _validate_run_controls(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if getattr(args, "profile_warmup_runs", 1) < 0 or getattr(args, "profile_runs", 1) <= 0:
        parser.error("--profile-warmup-runs must be nonnegative and --profile-runs positive")
    repeat = getattr(args, "repeat", None)
    if getattr(args, "warmup_runs", 0) < 0 or (repeat is not None and repeat <= 0):
        parser.error("--warmup-runs must be nonnegative and --repeat positive")
    if repeat is not None and getattr(args, "profile_dir", None) is not None:
        parser.error(
            "--repeat cannot be combined with --profile-dir; profile overhead affects latency"
        )


def parse_args(
    *,
    mode: Mode = "full",
    description: str | None = None,
) -> argparse.Namespace:
    if mode not in _MODES:
        raise ValueError(f"unknown mode: {mode}")
    spec = _MODE_SPECS[mode]
    parser = _build_parser(mode=mode, description=description)
    args = parser.parse_args()
    args.enable_thinking = mode == "thinking"
    args.cot = mode == "cot"
    if mode == "benchmark":
        args.enforce_eager = args.execution == "eager"
    if not spec.input_len:
        args.input_len = None
    if args.constraint_backend == "npu" and (args.enable_thinking or args.cot):
        parser.error("Native Ascend supports Beam Search only (not thinking or CoT)")

    if mode in _COT_MODES:
        _validate_cot_flags(parser, args)
    if mode in _BEAM_MODES:
        _validate_beam_catalog(parser, args)
    if args.enable_thinking or args.cot:
        _validate_thinking_sampling(parser, args)
    if mode in _BEAM_MODES:
        _validate_dynamic_beam(parser, args)
    _validate_run_controls(parser, args)
    return args


def prepare_args(
    *,
    mode: Mode = "full",
    description: str | None = None,
) -> argparse.Namespace:
    """Parse and validate one entrypoint."""
    args = parse_args(mode=mode, description=description)
    validate_common_args(args)
    validate_input_paths(args)
    if _MODE_SPECS[mode].beam:
        validate_run_args(args)
    return args


def validate_common_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")


def validate_input_paths(args: argparse.Namespace) -> None:
    for path in (args.model, args.prompt):
        if path is not None and not path.exists():
            raise FileNotFoundError(path)
    catalog = getattr(args, "catalog", None)
    if catalog is not None and not catalog.exists():
        if args.constraint_backend == "npu":
            raise FileNotFoundError(
                f"Constraint triples JSON not found: {catalog}. "
                "video_constraint_triples.json is generated from your catalog or dataset; "
                "it is not bundled with the repository. "
                "See examples/offline_inference/beam_search/README.md "
                "(Prepare the OneRec video task catalog) for download and generation "
                "commands, or use tools/constraints/build_constraint_triples.py "
                "with your own SID catalog. Pass the generated JSON with --catalog. "
                "The request has not started; it will not fall back to unconstrained Beam."
            )
        raise FileNotFoundError(catalog)


def validate_run_args(args: argparse.Namespace) -> None:
    """Validate Beam run controls; requires a parser built with Beam arguments."""
    if args.max_model_len <= 0:
        raise ValueError("--max-model-len must be positive")
    if args.beam_width <= 0:
        raise ValueError("--beam-width must be positive")
    if getattr(args, "candidate_width", None) is not None and args.candidate_width <= 0:
        raise ValueError("--candidate-width must be positive")
    if args.input_len is not None:
        if args.input_len < 2:
            raise ValueError("--input-len must be at least 2")
        if args.input_len + args.generated_steps + 1 > args.max_model_len:
            raise ValueError("prompt and generated tokens exceed --max-model-len")
    if args.print_beams <= 0:
        raise ValueError("--print-beams must be positive")


def onerec_engine_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if args.constraint_backend == "cuda":
        kwargs["compilation_config"] = {"ir_enable_torch_wrap": False}
    profile_dir = getattr(args, "profile_dir", None)
    if profile_dir is not None:
        profile_dir = profile_dir.resolve()
        profile_dir.mkdir(parents=True, exist_ok=True)
        kwargs["profiler_config"] = {
            "profiler": "torch",
            "torch_profiler_dir": str(profile_dir),
            "torch_profiler_with_stack": False,
            "torch_profiler_record_shapes": False,
            "torch_profiler_with_memory": False,
            "torch_profiler_use_gzip": False,
            "torch_profiler_dump_cuda_time_total": False,
            "ignore_frontend": True,
        }
    return kwargs


def percentile(ordered: list[float], fraction: float) -> float:
    """Return an interpolated percentile from ascending samples."""
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def isolate_prompts(prompts: list[Any], suffix: str) -> list[Any]:
    # Keep prefix caching enabled, but force full Prefill for every row/run.
    return [
        dict(
            prompt,
            prompt_token_ids=list(prompt["prompt_token_ids"]),
            cache_salt=f"{prompt['cache_salt']}-{suffix}",
        )
        for prompt in prompts
    ]


def make_prompt(tokenizer: Any, path: Path | None, input_len: int | None) -> list[int]:
    text = DEFAULT_PROMPT
    if path is not None:
        with path.open(encoding="utf-8", newline="") as prompt_file:
            text = prompt_file.read()
    source = tokenizer.encode(text, add_special_tokens=False)
    if input_len is None:
        return [int(token) for token in source]

    # input_len includes the begin token appended by beam_search.
    submitted_len = input_len - 1
    if submitted_len <= 0:
        raise ValueError("--input-len must be at least 2")
    if len(source) >= submitted_len:
        return [int(token) for token in source[-submitted_len:]]
    newline = tokenizer.encode("\n", add_special_tokens=False)
    if len(newline) != 1:
        raise RuntimeError(f"newline must map to exactly one token, got {newline}")
    return [int(newline[0])] * (submitted_len - len(source)) + [int(token) for token in source]
