#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared arguments and helpers for the offline Beam Search examples."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("USE_TF", "0")

BEGIN_TOKEN = "<|sid_begin|>"
END_TOKEN = "<|sid_end|>"
DEFAULT_PROMPT = "Recommend the next video."


Mode = Literal["full", "beam", "thinking", "cot", "benchmark"]


@dataclass(frozen=True)
class _ModeSpec:
    beam: bool
    thinking: bool
    cot: bool
    catalog_required: bool
    prompt_required: bool
    full_flags: bool
    input_len: bool
    max_tokens: bool
    profile: bool
    repeat_required: bool


_MODE_SPECS: dict[Mode, _ModeSpec] = {
    "full": _ModeSpec(
        beam=True,
        thinking=True,
        cot=True,
        catalog_required=False,
        prompt_required=False,
        full_flags=True,
        input_len=True,
        max_tokens=True,
        profile=True,
        repeat_required=False,
    ),
    "beam": _ModeSpec(
        beam=True,
        thinking=False,
        cot=False,
        catalog_required=False,
        prompt_required=False,
        full_flags=False,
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
        full_flags=False,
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
        full_flags=False,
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
        full_flags=False,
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
        "--model-runner",
        choices=("v1", "v2"),
        help="ModelRunner implementation; CUDA defaults to automatic selection, NPU to V1",
    )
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


def _add_engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument(
        "--execution",
        choices=("eager", "graph"),
        default="eager",
        help="NPU Decode execution mode; CUDA keeps its existing graph behavior",
    )


def _add_catalog_arg(parser: argparse.ArgumentParser, *, required: bool) -> None:
    parser.add_argument(
        "--catalog",
        type=Path,
        required=required,
        help="Constraint triples JSON (default: full-vocabulary Beam Search)",
    )


def _add_beam_args(
    parser: argparse.ArgumentParser, *, quickstart: bool, include_input_len: bool = True
) -> None:
    if include_input_len:
        parser.add_argument(
            "--input-len",
            type=int,
            default=None if quickstart else 1024,
            help="Fixed prompt length including the SID begin token (optional in the quickstart)",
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
        help="Candidates per beam row (1..256); defaults to --beam-width",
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
    include_profile: bool = True,
    require_repeat: bool = False,
) -> None:
    parser.add_argument(
        "--repeat",
        type=int,
        required=require_repeat,
        help="Benchmark this many batches without a profiler",
    )
    parser.add_argument(
        "--warmup-runs", type=int, default=3, help="Untimed warmup batches (requires --repeat)"
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Save Beam benchmark (--repeat required), or thinking output and timings",
    )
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


def _build_parser(
    *, mode: Mode, quickstart: bool, description: str | None
) -> argparse.ArgumentParser:
    spec = _MODE_SPECS[mode]
    parser = argparse.ArgumentParser(description=description or __doc__)
    _add_model_args(parser)
    _add_prompt_arg(parser, required=spec.prompt_required)
    _add_engine_args(parser)
    if spec.beam:
        _add_catalog_arg(parser, required=spec.catalog_required)
        _add_beam_args(
            parser,
            quickstart=quickstart,
            include_input_len=spec.input_len,
        )
    if spec.thinking:
        _add_sampling_args(parser, include_max_tokens=spec.max_tokens)
    if spec.cot:
        _add_cot_args(parser)
    if spec.full_flags:
        parser.add_argument(
            "--enable-thinking",
            action="store_true",
            help="Run ordinary LLM thinking instead of Beam Search",
        )
        parser.add_argument(
            "--cot",
            action="store_true",
            help="Use the same complete --prompt for thinking, then constrained SID Beam Search",
        )
    _add_run_controls(
        parser,
        include_profile=spec.profile,
        require_repeat=spec.repeat_required,
    )
    return parser


def _validate_mode_flags(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.cot and args.enable_thinking:
        parser.error("--cot and --enable-thinking are separate modes; choose one")
    if args.cot and args.cot_max_tokens <= 0:
        parser.error("--cot-max-tokens must be positive")
    if args.cot and args.catalog is None:
        parser.error("--cot requires --catalog for constrained SID generation")


def _validate_beam_catalog(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.catalog is not None and not args.enable_thinking and args.generated_steps != 3:
        parser.error(
            "constrained Beam requires --generated-steps 3 to match constraint_table_v1 depth"
        )


def _validate_thinking_conflicts(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.enable_thinking and (
        args.dynamic_beam_widths is not None or args.result_width is not None
    ):
        parser.error("--enable-thinking cannot be combined with dynamic Beam options")


def _validate_thinking_prompt(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.prompt is None:
        parser.error("--prompt is required with --enable-thinking or --cot")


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
    if args.warmup_runs < 0 or (args.repeat is not None and args.repeat <= 0):
        parser.error("--warmup-runs must be nonnegative and --repeat positive")
    if args.repeat is not None and getattr(args, "profile_dir", None) is not None:
        parser.error(
            "--repeat cannot be combined with --profile-dir; profile overhead affects latency"
        )
    if (
        args.output_json is not None
        and args.repeat is None
        and not (args.enable_thinking or args.cot)
    ):
        parser.error("--output-json requires --repeat")


def parse_args(
    *,
    mode: Mode = "full",
    quickstart: bool = False,
    description: str | None = None,
) -> argparse.Namespace:
    if mode not in _MODES:
        raise ValueError(f"unknown mode: {mode}")
    spec = _MODE_SPECS[mode]
    parser = _build_parser(mode=mode, quickstart=quickstart, description=description)
    args = parser.parse_args()
    if mode != "full":
        args.enable_thinking = mode == "thinking"
        args.cot = mode == "cot"
    if not spec.input_len:
        args.input_len = None

    if mode in _COT_MODES:
        _validate_mode_flags(parser, args)
    if mode in _BEAM_MODES:
        _validate_beam_catalog(parser, args)
    if args.enable_thinking or args.cot:
        _validate_thinking_prompt(parser, args)
    if mode in _COT_MODES:
        _validate_thinking_conflicts(parser, args)
    if args.enable_thinking or args.cot:
        _validate_thinking_sampling(parser, args)
    if mode in _BEAM_MODES:
        _validate_dynamic_beam(parser, args)
    _validate_run_controls(parser, args)
    return args


def prepare_args(
    *,
    mode: Mode = "full",
    quickstart: bool = False,
    description: str | None = None,
) -> argparse.Namespace:
    """Parse and validate an entrypoint, then select the ModelRunner."""
    args = parse_args(mode=mode, quickstart=quickstart, description=description)
    validate_common_args(args)
    validate_input_paths(args)
    if _MODE_SPECS[mode].beam and not args.enable_thinking:
        validate_run_args(args)
    configure_runner_env(args)
    return args


def validate_common_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")


def validate_input_paths(args: argparse.Namespace) -> None:
    paths = [args.model]
    if args.prompt is not None:
        paths.append(args.prompt)
    catalog = getattr(args, "catalog", None)
    if catalog is not None and not args.enable_thinking:
        paths.append(catalog)
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)


def validate_run_args(args: argparse.Namespace) -> None:
    """Validate Beam run controls; requires a parser built with Beam arguments."""
    if (
        not args.cot
        and args.input_len is not None
        and args.input_len + args.generated_steps + 1 > args.max_model_len
    ):
        raise ValueError("prompt and generated tokens exceed --max-model-len")
    if args.print_beams <= 0:
        raise ValueError("--print-beams must be positive")


def _normalize_model_runner(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return "1"
    if normalized in ("", "0", "false", "no", "off"):
        return "0"
    raise SystemExit(
        f"invalid VLLM_USE_V2_MODEL_RUNNER={value!r}; use 1/0, true/false, yes/no, or on/off"
    )


def configure_runner_env(args: argparse.Namespace) -> None:
    value = {"v1": "0", "v2": "1"}.get(args.model_runner)
    if value is None and "VLLM_USE_V2_MODEL_RUNNER" in os.environ:
        value = _normalize_model_runner(os.environ["VLLM_USE_V2_MODEL_RUNNER"])
    if value is None and args.constraint_backend == "npu":
        value = "0"
    if args.constraint_backend == "npu" and value == "1":
        raise SystemExit(
            "NPU Beam examples require ModelRunner V1; "
            "unset VLLM_USE_V2_MODEL_RUNNER or pass --model-runner v1"
        )
    if value is None:
        print("model_runner=auto", file=sys.stderr, flush=True)
        return
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = value
    print(f"model_runner={'V2' if value == '1' else 'V1'}", file=sys.stderr, flush=True)


def profiler_engine_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    profile_dir = getattr(args, "profile_dir", None)
    if profile_dir is None:
        return {}
    profile_dir = profile_dir.resolve()
    profile_dir.mkdir(parents=True, exist_ok=True)
    return {
        "profiler_config": {
            "profiler": "torch",
            "torch_profiler_dir": str(profile_dir),
            "torch_profiler_with_stack": False,
            "torch_profiler_record_shapes": False,
            "torch_profiler_with_memory": False,
            "torch_profiler_use_gzip": False,
            "torch_profiler_dump_cuda_time_total": False,
            "ignore_frontend": True,
        }
    }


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
