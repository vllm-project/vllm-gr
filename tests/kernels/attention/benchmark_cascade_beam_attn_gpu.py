# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Standalone latency benchmark for the cascade beam-attention GPU backend.

The default mode times the packed cascade. Use --compare-fused to compare
the optimized short-suffix baseline with production auto dispatch (default) or
a required fused kernel (--beam-decode-policy force_fused).
Each result records the requested policy and verifies the actual CUDA kernels.

Run directly, e.g.:
    python -m tests.kernels.attention.benchmark_cascade_beam_attn_gpu
    python -m tests.kernels.attention.benchmark_cascade_beam_attn_gpu --iter-num 200 --beam-widths 16 32 128
    python -m tests.kernels.attention.benchmark_cascade_beam_attn_gpu --compare-fused --seq-len 1 131 3 --fa-versions 2
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, get_args

import torch
from vllm.utils.torch_utils import set_random_seed

from tests.kernels.attention.cascade_beam_attn_utils import (
    NUM_HEADS,
    BeamAttnInputs,
    build_beam_attn_metadata,
    prepare_inputs,
    run_cascade_beam_attention,
)
from vllm_gr.config.models import BeamDecodePolicy

try:
    from vllm.vllm_flash_attn import (
        fa_version_unsupported_reason,
        is_fa_version_supported,
    )
except ImportError as e:
    raise SystemExit(f"vllm_flash_attn is not supported: {e}")


def _profile_dispatch(launch: Callable[[], None], fused: bool) -> tuple[dict[str, int], float]:
    """Inspect one warmed eager call, outside all timing intervals."""
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        launch()
        torch.cuda.synchronize()
    events = [
        event
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
        and not event.name.lower().startswith(("memcpy", "memset"))
    ]
    kernels = Counter(event.name for event in events)
    if fused:
        hit = kernels.total() == 1 and any("_fused_beam_decode_kernel" in k for k in kernels)
    else:
        hit = kernels.total() >= 2 and any("short_suffix" in k for k in kernels)
    if not hit:
        raise RuntimeError(f"Unexpected CUDA kernel trace for fused={fused}: {dict(kernels)}")
    return dict(kernels), sum(event.time_range.elapsed_us() for event in events)


def _latency_ms(launch: Callable[[], None], iterations: int, graph: bool) -> dict[str, float]:
    if graph:
        capture = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch()
            with torch.cuda.graph(capture, stream=stream):
                launch()
        torch.cuda.current_stream().wait_stream(stream)
        launch = capture.replay
        launch()  # Exclude first replay setup.
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iterations)
    ]
    # CUDA events are initialized lazily. Keep that work outside the intervals.
    for start, end in pairs:
        start.record()
        end.record()
    torch.cuda.synchronize()
    for start, end in pairs:
        start.record()
        launch()
        end.record()
    torch.cuda.synchronize()
    samples = torch.tensor([s.elapsed_time(e) for s, e in pairs], device="cpu")
    return {
        "mean": samples.mean().item(),
        "p50": samples.quantile(0.50).item(),
        "p99": samples.quantile(0.99).item(),
    }


def _compare_fused(
    inputs: BeamAttnInputs,
    metadata: Any,
    iterations: int,
    warmup: int,
    modes: Sequence[str],
    policy: BeamDecodePolicy,
) -> None:
    from vllm_gr.v1.attention.backends import beam_attn_gpu
    from vllm_gr.v1.attention.backends.beam_prefix_policy import PrefixShape, device_fingerprint
    from vllm_gr.v1.attention.backends.cuda.beam_decode_policy import resolve_beam_decode_plan

    from vllm_gr.v1.attention.backends.cuda.beam_decode_profiles import (
        beam_decode_kv_layout,
        load_decode_calibration,
    )

    metadata.explicit_fa_version = inputs.fa_version
    fingerprint = device_fingerprint(inputs.query.device.index)
    geometry = (
        str(inputs.query.dtype),
        inputs.query.shape[1],
        inputs.num_kv_heads,
        inputs.head_size,
        inputs.block_size,
    )
    execution = (
        metadata.prefix_max_seq_len,
        inputs.session.pools[0].unshared_key.shape[3],
        beam_decode_kv_layout(inputs.key_cache, inputs.value_cache),
    )
    calibration = (
        load_decode_calibration(fingerprint, inputs.fa_version, geometry, context=execution)
        if policy == "auto"
        else None
    )
    # Each benchmark graph captures a single shape and the same plan as a keyed stage graph.
    config = resolve_beam_decode_plan(
        PrefixShape(
            batch=inputs.batch_size,
            width=inputs.beam_width,
            length=inputs.shared_tokens_len,
            heads=inputs.query.shape[1],
            kv_heads=inputs.num_kv_heads,
            dim=inputs.head_size,
            dtype=str(inputs.query.dtype),
            block_size=inputs.block_size,
        ),
        prefix_lengths=metadata.prefix_seqlens_kv_cpu,
        suffix_length=metadata.incremental_suffix_kv_len,
        fa_version=inputs.fa_version,
        fingerprint=fingerprint,
        mode=policy,
        calibration=calibration,
        context=execution,
    )
    context = inputs.session.context
    context.enable_short_suffix_attention = True
    shape = {
        "batch": inputs.batch_size,
        "beam_width": inputs.beam_width,
        "q_heads": inputs.query.shape[1],
        "kv_heads": inputs.num_kv_heads,
        "head_dim": inputs.head_size,
        "prefix_len": inputs.shared_tokens_len,
        "suffix_len": inputs.suffix_kv_len,
        "page_size": inputs.block_size,
        "dtype": str(inputs.query.dtype),
        "fa": inputs.fa_version,
        "gpu": torch.cuda.get_device_name(inputs.query.device),
        "iterations": iterations,
    }
    baseline_p50 = {}
    outputs = []
    for fused in (False, True):
        context.enable_fused_beam_decode = fused
        context.beam_decode_policy = policy if fused else "auto"
        metadata.beam_decode_config = config if fused else None
        metadata.beam_decode_calibration = calibration if fused else None
        metadata.beam_decode_fa_version = inputs.fa_version
        output = torch.empty_like(inputs.query)
        outputs.append(output)
        launch = partial(
            beam_attn_gpu.cascade_attention,
            output=output,
            query=inputs.query,
            key_cache=inputs.key_cache,
            value_cache=inputs.value_cache,
            attn_metadata=metadata,
            sliding_window_size=(-1, -1),
            scale=inputs.scale,
            logits_soft_cap=inputs.soft_cap,
            vllm_flash_attn_version=inputs.fa_version,
            beam_pool=inputs.session.pools[0],
        )
        for _ in range(max(1, warmup)):
            launch()
        torch.cuda.synchronize()
        expected_fused = fused and (policy != "auto" or config is not None)
        kernels, kernel_us = _profile_dispatch(launch, expected_fused)
        for mode in modes:
            latency = _latency_ms(launch, iterations, graph=mode == "graph")
            if not fused:
                baseline_p50[mode] = latency["p50"]
            print(
                json.dumps(
                    {
                        **shape,
                        "path": "fused" if expected_fused else "optimized",
                        "fused_opt_in": fused,
                        "beam_decode_policy_requested": policy if fused else "native",
                        "mode": mode,
                        "eager_profile_kernels": kernels,
                        "eager_profile_kernel_sum_us": kernel_us,
                        "latency_ms": latency,
                        "p50_speedup": baseline_p50[mode] / latency["p50"],
                    }
                ),
                flush=True,
            )
    tolerance = 2e-3 if inputs.query.dtype == torch.float16 else 1.6e-2
    torch.testing.assert_close(outputs[0], outputs[1], rtol=tolerance, atol=tolerance)


# Each measurement uses prebuilt incremental metadata and an initialized KV pool.
# It excludes fixture/metadata construction and measures the cascade attention call.
def benchmark_one(
    batch_size: int,
    beam_width: int,
    seq_lens_and_common_prefix: tuple[int, int, int],
    num_heads: tuple[int, int],
    head_size: int,
    dtype: torch.dtype,
    block_size: int,
    soft_cap: float | None,
    fa_version: int,
    iter_num: int,
    warmup_iters: int,
    *,
    compare_fused: bool = False,
    beam_decode_policy: BeamDecodePolicy = "auto",
    execution_modes: Sequence[str] = ("eager", "graph"),
) -> float | None:
    if not is_fa_version_supported(fa_version):
        reason = fa_version_unsupported_reason(fa_version)
        if compare_fused and beam_decode_policy != "auto":
            raise RuntimeError(
                f"Cannot compare required {beam_decode_policy} against FA{fa_version}: {reason}"
            )
        print(f"Skipping fa_version={fa_version}: {reason}")
        return None

    device = torch.device("cuda")
    set_random_seed(0)

    num_query_heads, num_kv_heads = num_heads
    q_seq_len, kv_seq_len, suffix_kv_len = seq_lens_and_common_prefix

    inputs = prepare_inputs(
        batch_size=batch_size,
        beam_width=beam_width,
        num_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        q_seq_len=q_seq_len,
        kv_seq_len=kv_seq_len,
        block_size=block_size,
        dtype=dtype,
        soft_cap=soft_cap,
        fa_version=fa_version,
        suffix_kv_len=suffix_kv_len,
        device=device,
    )

    metadata = build_beam_attn_metadata(inputs, device)
    if compare_fused:
        with torch.inference_mode():
            _compare_fused(
                inputs, metadata, iter_num, warmup_iters, execution_modes, beam_decode_policy
            )
        return None

    def run_once() -> torch.Tensor:
        return run_cascade_beam_attention(
            inputs,
            device=device,
            vllm_flash_attn_version=inputs.fa_version,
            logits_soft_cap=inputs.soft_cap,
            metadata=metadata,
        )

    with torch.inference_mode():
        for _ in range(warmup_iters):
            run_once()
        torch.accelerator.synchronize()

        start_event = torch.Event(enable_timing=True)
        end_event = torch.Event(enable_timing=True)

        start_event.record()
        for _ in range(iter_num):
            run_once()
        end_event.record()
        torch.accelerator.synchronize()

    elapsed_time_ms = float(start_event.elapsed_time(end_event) / iter_num)
    print(
        f"batch_size={batch_size}, beam_width={beam_width}, "
        f"seq_lens={seq_lens_and_common_prefix}, num_heads={num_heads}, "
        f"head_size={head_size}, dtype={dtype}, block_size={block_size}, "
        f"soft_cap={soft_cap}, fa_version={fa_version}, "
        f"avg_time={elapsed_time_ms:.3f} ms"
    )
    return elapsed_time_ms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8])
    parser.add_argument("--beam-widths", type=int, nargs="+", default=[16, 32, 128])
    parser.add_argument(
        "--seq-len",
        type=int,
        nargs=3,
        default=[1, 2048, 8],
        metavar=("Q_SEQ_LEN", "KV_SEQ_LEN", "SUFFIX_KV_LEN"),
    )
    parser.add_argument("--head-sizes", type=int, nargs="+")
    parser.add_argument("--num-heads", type=int, nargs=2, metavar=("Q_HEADS", "KV_HEADS"))
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[16, 32])
    parser.add_argument(
        "--dtypes",
        type=str,
        nargs="+",
        default=["float16", "bfloat16"],
        choices=["float16", "bfloat16"],
    )
    parser.add_argument("--soft-caps", type=float, nargs="+")
    parser.add_argument("--fa-versions", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--iter-num", type=int, default=100)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--compare-fused", action="store_true")
    parser.add_argument(
        "--beam-decode-policy",
        choices=get_args(BeamDecodePolicy),
        default="auto",
        help="Policy to compare with native in --compare-fused (default: production auto dispatch).",
    )
    parser.add_argument(
        "--execution-modes",
        nargs="+",
        choices=["eager", "graph"],
        default=["eager", "graph"],
        help="Execution modes for --compare-fused (default: both).",
    )
    args = parser.parse_args()
    if not args.compare_fused and args.beam_decode_policy != "auto":
        parser.error("--beam-decode-policy requires --compare-fused")
    if args.head_sizes is None:
        args.head_sizes = [64, 128] if args.compare_fused else [128, 256]
    if args.soft_caps is None:
        args.soft_caps = [0.0] if args.compare_fused else [0.0, 50.0]
    if args.compare_fused and any(args.soft_caps):
        parser.error("--compare-fused requires zero soft cap")
    if args.iter_num < 1 or args.warmup_iters < 0:
        parser.error("timing needs at least one iteration and nonnegative warmup")
    return args


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark.")

    args = parse_args()
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16}
    dtypes = [dtype_map[d] for d in args.dtypes]
    seq_lens_and_common_prefix = tuple(args.seq_len)

    combos = itertools.product(
        args.batch_sizes,
        args.beam_widths,
        [tuple(args.num_heads)] if args.num_heads else NUM_HEADS,
        args.head_sizes,
        dtypes,
        args.block_sizes,
        args.soft_caps,
        args.fa_versions,
    )
    for (
        batch_size,
        beam_width,
        num_heads,
        head_size,
        dtype,
        block_size,
        soft_cap,
        fa_version,
    ) in combos:
        benchmark_one(
            batch_size=batch_size,
            beam_width=beam_width,
            seq_lens_and_common_prefix=seq_lens_and_common_prefix,
            num_heads=num_heads,
            head_size=head_size,
            dtype=dtype,
            block_size=block_size,
            soft_cap=soft_cap or None,
            fa_version=fa_version,
            iter_num=args.iter_num,
            warmup_iters=args.warmup_iters,
            compare_fused=args.compare_fused,
            beam_decode_policy=args.beam_decode_policy,
            execution_modes=args.execution_modes,
        )


if __name__ == "__main__":
    main()
