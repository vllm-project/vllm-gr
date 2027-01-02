# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Tune and benchmark the launch parameters of the hierarchical CUDA Beam Top-K.

The kernel is ``_hierarchical_topk_out`` in ``vllm_gr/ops/cuda/beam_selection.py``:
a local Top-K per candidate list followed by multi-level merges. Every
candidate runs through that production function with an explicit config,
using the inputs production passes: a validity mask, ``mask_invalid_indices``
and S winners from W * K candidates.

For each shape and kernel batch size the tuner times the default config,
sweeps ``LOCAL_TILE_SIZE``, the local and merge ``num_warps`` and the merge
``fan_in``, and keeps a candidate only if its winners are bit-identical to the
default (itself checked against a torch reference) and it is faster by
``--margin`` in an interleaved A/B re-measurement. It writes one table per
shape in the format read by ``vllm_gr.ops.tuning``.

It then reports the total Top-K time of one Decode step for B requests in two
modes: ``per-request`` (one call with kernel batch 1 per request, as
``BeamBatchSearchRunner`` does today) and ``batched`` (one call with kernel
batch B). Timing uses eager launches by default; ``--timing graph`` measures
CUDA graph replay.

Usage::

    python benchmarks/kernels/tune_beam_topk.py --out results
    GR_TUNED_CONFIG_DIR=results/tuned_configs vllm serve ...

    # CPU check of the harness against the reference (Triton interpreter):
    TRITON_INTERPRET=1 python benchmarks/kernels/tune_beam_topk.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields
from functools import partial
from pathlib import Path
from typing import Any

import torch

from vllm_gr.ops.cuda import beam_selection as bs
from vllm_gr.ops.cuda.kernel_tuning import cuda_device_name, tuned_configs_enabled
from vllm_gr.ops.tuning import config_filename

# (W, K, S): beam width, candidates per beam, selection width (S = W in Decode).
DEFAULT_SHAPES = [
    (32, 32, 32),
    (64, 64, 64),
    (128, 128, 128),
    (256, 256, 256),
    (256, 128, 256),
    (256, 64, 256),
]
DEFAULT_BATCHES = (1, 2, 4, 8)
WARPS = (2, 4, 8, 16)
FAN_INS = (2, 4, 8, 16)
_INVALID_KEY = 2**31 - 1
# Triton reads this before Python starts; interpreter runs never time or name a GPU.
_INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"

Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
Result = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class Config:
    LOCAL_TILE_SIZE: int
    local_num_warps: int
    fan_in: int
    merge_num_warps: int


assert tuple(field.name for field in fields(Config)) == bs.BEAM_TOPK.params


def _pow2(value: int) -> int:
    return 1 << max(0, value - 1).bit_length()


def _shape(w: int, k: int, s: int) -> dict[str, int | str]:
    return {"W": w, "K": k, "S": s, "dtype": "fp32"}


def default_config(w: int, k: int, s: int) -> Config:
    return Config(**bs.BEAM_TOPK.default(_shape(w, k, s)))


def _is_valid(config: Config, w: int, k: int, s: int) -> bool:
    try:
        bs.BEAM_TOPK.validate(asdict(config), _shape(w, k, s))
    except ValueError:
        return False
    return True


def _launch(config: Config, w: int, k: int, s: int) -> tuple[int, ...]:
    """Parameters the kernels actually see; equal tuples launch identically."""

    lists, block = bs._beam_selection_tiling(w, k, s, config.LOCAL_TILE_SIZE)
    if lists == 1:
        return (block, config.local_num_warps)
    return (block, config.local_num_warps, config.fan_in, config.merge_num_warps)


def search_space(
    w: int, k: int, s: int, max_block: int, warps: Sequence[int] = WARPS
) -> list[Config]:
    """Valid, launch-distinct configs for one shape; the default comes first."""

    default = default_config(w, k, s)
    # A list is at least S wide, so with fewer candidates than S (a bootstrap
    # such as 1x128x256) the only tile is pow2(S): one list whose warps still vary.
    widest = max(_pow2(s), min(_pow2(w * k), max_block))
    tiles = [t for t in (2**i for i in range(4, 14)) if _pow2(s) <= t <= widest]
    seen = {_launch(default, w, k, s)}
    space = [default]
    for tile in tiles:
        single_list = math.ceil(w * k / tile) == 1
        fans = (
            [default.fan_in] if single_list else [f for f in FAN_INS if _pow2(f * s) <= max_block]
        )
        merge_warps = [default.merge_num_warps] if single_list else list(warps)
        for local_warps in warps:
            for fan_in in fans:
                for merge_num_warps in merge_warps:
                    config = Config(tile, local_warps, fan_in, merge_num_warps)
                    launch = _launch(config, w, k, s)
                    if launch not in seen and _is_valid(config, w, k, s):
                        seen.add(launch)
                        space.append(config)
    return space


class TopK:
    """The production Top-K with an explicit config and scratch sized for it."""

    def __init__(
        self, kernel_batch: int, w: int, k: int, s: int, config: Config, device: torch.device
    ) -> None:
        self.shape = (kernel_batch, w, k, s)
        # Resolved once, as the runtime caches it, so timing sees the production path.
        self.launch = bs._beam_topk_launch(asdict(config), w, k, s)
        self.scratch = bs.BeamSelectionScratch(
            *(
                torch.empty((kernel_batch, self.launch.required_slots), dtype=dtype, device=device)
                for dtype in (torch.float32, torch.int32, torch.float32, torch.int32)
            )
        )
        self.scratch_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (getattr(self.scratch, field.name) for field in fields(self.scratch))
        )

    def run(
        self, cumulative: torch.Tensor, logprobs: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """The timed launch: like the runtime, it returns the scratch buffers unsliced."""

        kernel_batch, w, k, s = self.shape
        return bs._hierarchical_topk_out(
            cumulative,
            logprobs,
            mask,
            kernel_batch,
            w,
            k,
            s,
            self.scratch,
            mask_invalid_indices=True,
            launch=self.launch,
        )

    def select(
        self, cumulative: torch.Tensor, logprobs: torch.Tensor, mask: torch.Tensor
    ) -> Result:
        """Run once and return the S winners, for correctness checks."""

        scores, indices, _ = self.run(cumulative, logprobs, mask)
        s = self.shape[3]
        return scores[:, :s], indices[:, :s]


def make_inputs(b: int, w: int, k: int, seed: int, device: torch.device) -> Inputs:
    """B requests of sorted per-beam log probabilities with ties, dead beams, NaN and -inf."""

    generator = torch.Generator().manual_seed(seed)
    rows = b * w
    cumulative = torch.randn(rows, 1, generator=generator) * 4 - 10
    logprobs = -(torch.rand(rows, k, generator=generator) * 12)
    logprobs = logprobs.sort(dim=1, descending=True).values
    # Quantize so exact score ties are common and the index tie-break matters.
    cumulative, logprobs = (cumulative * 16).round() / 16, (logprobs * 16).round() / 16
    cumulative[torch.rand(rows, generator=generator) < 0.05] = float("-inf")
    logprobs[torch.rand(rows, k, generator=generator) < 0.002] = float("nan")
    logprobs[torch.rand(rows, k, generator=generator) < 0.01] = float("-inf")
    mask = torch.rand(rows, k, generator=generator) > 0.2
    return cumulative.to(device), logprobs.to(device), mask.to(device)


def request_slices(inputs: Inputs, b: int, w: int) -> list[Inputs]:
    """Per-request row views, as ``BeamBatchSearchRunner`` passes them."""

    rows = [slice(i * w, (i + 1) * w) for i in range(b)]
    return [(inputs[0][r], inputs[1][r], inputs[2][r]) for r in rows]


def torch_reference(inputs: Inputs, b: int, w: int, k: int, s: int) -> Result:
    """Score descending, then flat index ascending; masked lanes report index -1.

    Like the kernel, a selection wider than the ``W * K`` candidates (a step-0
    bootstrap) pads its tail with ``-inf`` scores and index -1.
    """

    cumulative, logprobs, mask = inputs
    score = cumulative + logprobs
    invalid = ~mask
    score = torch.where(torch.isnan(score) | invalid, float("-inf"), score)
    score = torch.where(score == 0, 0.0, score)  # -0.0 ranks as 0.0
    score, invalid = score.reshape(b, w * k), invalid.reshape(b, w * k)
    flat = torch.arange(w * k, device=score.device).expand(b, -1)
    key = torch.where(invalid, _INVALID_KEY, flat)
    by_key = torch.sort(key, dim=1, stable=True).indices
    by_score = torch.sort(score.gather(1, by_key), dim=1, descending=True, stable=True)
    order = by_key.gather(1, by_score.indices)[:, :s]
    indices = key.gather(1, order)
    indices = torch.where(indices == _INVALID_KEY, -1, indices).int()
    scores = by_score.values[:, :s]
    pad = s - scores.shape[1]
    return (
        torch.nn.functional.pad(scores, (0, pad), value=float("-inf")),
        torch.nn.functional.pad(indices, (0, pad), value=-1),
    )


def same(a: Result, b: Result) -> bool:
    return torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def _capture(fn: Callable[[], object], reps: int) -> Callable[[], None]:
    device = torch.device("cuda", torch.accelerator.current_device_index())
    stream = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]
    side.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        fn()
        with torch.cuda.graph(graph, stream=side):
            for _ in range(reps):
                fn()
    stream.wait_stream(side)
    return graph.replay


def time_us(fn: Callable[[], object], args: argparse.Namespace) -> list[float]:
    """Per-call times in microseconds, one per trial."""

    if _INTERPRETED or not torch.cuda.is_available():  # pipeline check, not a measurement
        began = time.perf_counter()
        fn()
        return [(time.perf_counter() - began) * 1e6] * args.trials
    for _ in range(5):
        fn()
    torch.accelerator.synchronize()
    reps = 20 if args.timing == "graph" else 1
    step = _capture(fn, reps) if reps > 1 else fn
    iters = max(1, args.calls // reps)
    times = []
    for _ in range(args.trials):
        start, end = torch.Event(enable_timing=True), torch.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            step()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / (iters * reps))
    return times


def _stats(times: list[float]) -> tuple[float, float, float]:
    ordered = sorted(times)

    def quantile(p: float) -> float:
        return ordered[round(p * (len(ordered) - 1))]

    return statistics.median(ordered), quantile(0.1), quantile(0.9)


def tune_kernel_batch(
    w: int,
    k: int,
    s: int,
    kernel_batch: int,
    space: list[Config],
    args: argparse.Namespace,
    device: torch.device,
    writer: Any,
) -> tuple[Config, float, float]:
    """Return the chosen config and the default and chosen medians in microseconds."""

    inputs = make_inputs(kernel_batch, w, k, args.seed + kernel_batch, device)
    default = TopK(kernel_batch, w, k, s, space[0], device)
    scores, indices = default.select(*inputs)
    want = (scores.clone(), indices.clone())
    if not same(want, torch_reference(inputs, kernel_batch, w, k, s)):
        sys.exit(f"default != torch reference at W={w} K={k} S={s} kernel_batch={kernel_batch}")
    best, best_us, default_us = space[0], math.inf, math.inf
    for config in space:
        row = [w, k, s, kernel_batch, *asdict(config).values()]
        try:
            op = default if config == space[0] else TopK(kernel_batch, w, k, s, config, device)
            exact = same(op.select(*inputs), want)
        except Exception as exc:  # compile or launch failure, e.g. out of resources
            writer.writerow([*row, f"error: {type(exc).__name__}", "", "", "", ""])
            continue
        if not exact:
            writer.writerow([*row, "mismatch", "", "", "", op.scratch_bytes])
            continue
        median, p10, p90 = _stats(time_us(lambda: op.run(*inputs), args))
        writer.writerow([*row, "ok", f"{median:.3f}", f"{p10:.3f}", f"{p90:.3f}", op.scratch_bytes])
        if config == space[0]:
            default_us = median
        if median < best_us:
            best, best_us = config, median
    if best != space[0] and not _INTERPRETED:
        chosen = TopK(kernel_batch, w, k, s, best, device)
        rounds: list[tuple[float, float]] = []
        for index in range(args.confirm_rounds):
            # Alternate which side runs first so drift within a round favors neither.
            order = (default, chosen) if index % 2 == 0 else (chosen, default)
            times = {op: statistics.median(time_us(partial(op.run, *inputs), args)) for op in order}
            rounds.append((times[default], times[chosen]))
        default_us = statistics.median(pair[0] for pair in rounds)
        best_us = statistics.median(pair[1] for pair in rounds)
        if not confirms_speedup(rounds, args.margin):
            best, best_us = space[0], default_us
    return best, default_us, best_us


def confirms_speedup(rounds: Sequence[tuple[float, float]], margin: float) -> bool:
    """Whether the median per-round candidate/default time ratio clears ``margin``.

    Pairing each round keeps a clock change between rounds from reading as a win.
    """

    return statistics.median(chosen / default for default, chosen in rounds) <= 1 - margin


def step_time(
    w: int,
    k: int,
    s: int,
    b: int,
    mode: str,
    config: Config,
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    """Median Top-K time of one Decode step of B requests in ``mode``."""

    inputs = make_inputs(b, w, k, args.seed + 100 + b, device)
    if mode == "per-request":
        op = TopK(1, w, k, s, config, device)
        parts = request_slices(inputs, b, w)

        def fn() -> None:
            for part in parts:
                op.run(*part)
    else:
        op = TopK(b, w, k, s, config, device)

        def fn() -> None:
            op.run(*inputs)

    return _stats(time_us(fn, args))[0]


def self_test() -> None:
    """Interpreter check: default == reference, per-request == batched, candidates == default."""

    device = torch.device("cpu")
    count = 0
    for w, k, s, b in [(8, 8, 8, 2), (16, 8, 16, 1), (32, 32, 32, 2), (8, 4, 8, 1)]:
        inputs = make_inputs(b, w, k, w + k + b, device)
        want = torch_reference(inputs, b, w, k, s)
        space = search_space(w, k, s, max_block=1024, warps=(4,))
        assert same(TopK(b, w, k, s, space[0], device).select(*inputs), want), (w, k, s, b)
        per_request = [
            TopK(1, w, k, s, space[0], device).select(*part)
            for part in request_slices(inputs, b, w)
        ]
        merged = (torch.cat([r[0] for r in per_request]), torch.cat([r[1] for r in per_request]))
        assert same(merged, want), ("per-request", w, k, s, b)
        for config in space[1:12]:
            assert same(TopK(b, w, k, s, config, device).select(*inputs), want), (
                config,
                w,
                k,
                s,
                b,
            )
            count += 1
    print(f"self-test passed: {count} candidate configs bit-identical to the reference")


def parse_shapes(text: str) -> list[tuple[int, int, int]]:
    shapes = []
    for item in text.split(","):
        parts = [int(x) for x in item.lower().split("x")]
        if len(parts) == 2:
            parts.append(parts[0])  # S defaults to W
        if len(parts) != 3:
            raise argparse.ArgumentTypeError(f"bad shape {item!r}; use WxK or WxKxS")
        shapes.append((parts[0], parts[1], parts[2]))
    return shapes


def parse_batches(text: str) -> list[int]:
    return sorted({int(x) for x in text.split(",")})


def env_info(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(bs.__file__).resolve().parents[3]
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "triton": _triton_version(),
        "cuda": torch.version.cuda,
        "args": {key: str(value) for key, value in vars(args).items()},
        "vllm_gr_path": str(root),
    }
    try:
        info["vllm_gr_commit"] = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        info["vllm_gr_commit"] = "unknown"
    if torch.cuda.is_available():
        index = torch.accelerator.current_device_index()
        info["gpu"] = torch.cuda.get_device_name(index)
        info["sm_count"] = torch.cuda.get_device_properties(index).multi_processor_count
        try:
            info["nvidia_smi"] = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,"
                    "power.limit,temperature.gpu",
                    "--format=csv",
                ],
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            info["nvidia_smi"] = "unavailable"
    return info


def _triton_version() -> str:
    import triton

    return str(triton.__version__)


def _config_text(config: Config, w: int, k: int, s: int) -> str:
    if config == default_config(w, k, s):
        return "default"
    return (
        f"tile={config.LOCAL_TILE_SIZE} lw={config.local_num_warps} "
        f"fan_in={config.fan_in} mw={config.merge_num_warps}"
    )


def write_summary(
    path: Path,
    rows: list[dict[str, Any]],
    modes: Sequence[str],
    info: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    title = "baseline" if args.baseline_only else "tuning"
    lines = [
        f"# Beam Top-K {title}: {info.get('gpu', 'CPU')}",
        "",
        f"torch {info['torch']}, triton {info['triton']}, vllm-gr `{info['vllm_gr_commit'][:10]}`. "
        f"Total Top-K time of one Decode step for B requests (median, us), {args.timing} "
        "launches, validity mask on, `mask_invalid_indices=True`. per-request = one call with "
        "kernel batch 1 per request; batched = one call with kernel batch B.",
        "",
    ]
    head, sep = ["W", "K", "S", "B"], ["---"] * 4
    for mode in modes:
        head += [f"{mode} default", f"{mode} tuned", f"{mode} gain"]
    if len(modes) == 2:
        head += ["batching gain (default)", "config (per-request / batched)"]
    sep = ["---"] * len(head)
    lines += ["| " + " | ".join(head) + " |", "| " + " | ".join(sep) + " |"]
    for row in rows:
        w, k, s = row["W"], row["K"], row["S"]
        cells = [str(row[key]) for key in ("W", "K", "S", "B")]
        for mode in modes:
            default_us, tuned_us = row[f"{mode}:default"], row[f"{mode}:tuned"]
            cells += [f"{default_us:.1f}", f"{tuned_us:.1f}", f"{default_us / tuned_us:.2f}x"]
        if len(modes) == 2:
            cells += [
                f"{row['per-request:default'] / row['batched:default']:.2f}x",
                f"{_config_text(row['per-request:config'], w, k, s)} / "
                f"{_config_text(row['batched:config'], w, k, s)}",
            ]
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--shapes", type=parse_shapes, default=DEFAULT_SHAPES, help="comma list of WxK or WxKxS"
    )
    parser.add_argument(
        "--batches",
        type=parse_batches,
        default=list(DEFAULT_BATCHES),
        help="requests per Decode step (default 1,2,4,8)",
    )
    parser.add_argument("--mode", choices=("both", "per-request", "batched"), default="both")
    parser.add_argument("--timing", choices=("eager", "graph"), default="eager")
    parser.add_argument("--baseline-only", action="store_true", help="time the default only")
    parser.add_argument("--quick", action="store_true", help="sweep num_warps in {4, 8} only")
    parser.add_argument(
        "--max-block", type=int, default=4096, help="widest local list or merge to try"
    )
    parser.add_argument("--calls", type=int, default=200, help="calls per timing trial")
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--margin", type=float, default=0.03, help="min speedup to accept")
    parser.add_argument("--confirm-rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--self-test", action="store_true", help="CPU interpreter check")
    return parser


# Device name of tables written by an interpreter run; it never matches a GPU.
INTERPRETER_DEVICE_NAME = "TRITON_INTERPRETER"


def target_device() -> tuple[torch.device, str]:
    """The device to tune and the device name its tables are keyed by."""

    if _INTERPRETED:
        # Interpreter timings are simulated on the CPU; never key them by a real GPU.
        return torch.device("cpu"), INTERPRETER_DEVICE_NAME
    if not torch.cuda.is_available():
        sys.exit("No CUDA device. Use TRITON_INTERPRET=1 ... --self-test for a CPU check.")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    if not tuned_configs_enabled(device):
        sys.exit("Tuned Beam Top-K tables apply to NVIDIA CUDA devices only.")
    return device, cuda_device_name(device)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.self_test:
        if not _INTERPRETED:
            sys.exit("--self-test needs TRITON_INTERPRET=1 set before Python starts")
        self_test()
        return
    device, device_name = target_device()

    modes = ("per-request", "batched") if args.mode == "both" else (args.mode,)
    kernel_batches = sorted(
        ({1} if "per-request" in modes else set())
        | (set(args.batches) if "batched" in modes else set())
    )
    warps = (4, 8) if args.quick else WARPS
    out: Path = args.out
    tables = out / "tuned_configs" / bs.BEAM_TOPK.name
    tables.mkdir(parents=True, exist_ok=True)
    info = env_info(args)
    (out / "env.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(
        f"device {info.get('gpu', 'CPU')} | torch {info['torch']} | triton {info['triton']} | "
        f"vllm-gr {info['vllm_gr_commit'][:10]} | timing={args.timing} | modes={','.join(modes)}"
    )

    rows: list[dict[str, Any]] = []
    with (out / "candidates.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "W",
                "K",
                "S",
                "kernel_batch",
                *bs.BEAM_TOPK.params,
                "status",
                "median_us",
                "p10_us",
                "p90_us",
                "scratch_bytes",
            ]
        )
        for w, k, s in args.shapes:
            default = default_config(w, k, s)
            chosen = dict.fromkeys(kernel_batches, default)
            if not args.baseline_only:
                space = search_space(w, k, s, args.max_block, warps)
                table: dict[str, Any] = {
                    "spec_version": bs.BEAM_TOPK.spec_version,
                    "triton_version": info["triton"],
                    "timing": args.timing,
                }
                for kernel_batch in kernel_batches:
                    start = time.time()
                    config, default_us, tuned_us = tune_kernel_batch(
                        w, k, s, kernel_batch, space, args, device, writer
                    )
                    csv_file.flush()
                    chosen[kernel_batch] = config
                    table[str(kernel_batch)] = asdict(config)
                    print(
                        f"W={w} K={k} S={s} kernel_batch={kernel_batch}: default "
                        f"{default_us:.2f} us, tuned {tuned_us:.2f} us "
                        f"({default_us / tuned_us:.2f}x) {_config_text(config, w, k, s)} | "
                        f"{len(space)} configs, {time.time() - start:.0f}s"
                    )
                name = config_filename(_shape(w, k, s), device_name)
                (tables / name).write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
            for b in args.batches:
                row: dict[str, Any] = {"W": w, "K": k, "S": s, "B": b}
                for mode in modes:
                    config = chosen[1 if mode == "per-request" else b]
                    row[f"{mode}:default"] = step_time(w, k, s, b, mode, default, args, device)
                    row[f"{mode}:tuned"] = (
                        row[f"{mode}:default"]
                        if config == default
                        else step_time(w, k, s, b, mode, config, args, device)
                    )
                    row[f"{mode}:config"] = config
                rows.append(row)
                print(
                    f"W={w} K={k} S={s} B={b}: "
                    + " | ".join(
                        f"{mode} default {row[mode + ':default']:.1f} us, "
                        f"tuned {row[mode + ':tuned']:.1f} us"
                        for mode in modes
                    )
                )
    write_summary(out / "summary.md", rows, modes, info, args)
    print(f"Wrote {out}/summary.md, candidates.csv, env.json", end="")
    if not args.baseline_only:
        print(f" and {tables}/*.json; try them with GR_TUNED_CONFIG_DIR={tables.parent}")
    else:
        print()


if __name__ == "__main__":
    main()
