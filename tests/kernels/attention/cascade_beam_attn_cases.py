# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Torch-free parameters for the cascade Beam attention tests.

The CPU level-policy tests classify the CUDA case table, so this module must
import without an accelerator runtime.
"""

from __future__ import annotations

from itertools import product

NUM_HEADS = [(4, 4), (8, 2), (16, 2)]
# (queries per beam, complete KV length, suffix KV length).
CASES = [(1, 32, 8), (1, 64, 4), (1, 16, 4), (1, 16, 7), (1, 128, 1), (1, 32, 7)]
NO_SHARED_PREFIX_CASE = (1, 8, 8)
GPU_CASES = [NO_SHARED_PREFIX_CASE, *CASES]
NPU_CASES = CASES

GPU_BATCH_SIZES = (1, 4)
GPU_BEAM_WIDTHS = (16, 32)
GPU_HEAD_SIZES = (128, 256)
GPU_BLOCK_SIZES = (16, 32)
GPU_DTYPES = ("float16", "bfloat16")
GPU_SOFT_CAPS = (None, 50)
GPU_FA_VERSIONS = (2, 3)

# Every (batch_size, beam_width, head_size, block_size), from the smallest shape
# to the largest. Shape -1 - i has every value of shape i flipped.
GPU_SHAPES = list(product(GPU_BATCH_SIZES, GPU_BEAM_WIDTHS, GPU_HEAD_SIZES, GPU_BLOCK_SIZES))
# Not every order covers all three-parameter combinations; the CPU test checks this one.
GPU_MIXED_SHAPE_ORDER = (1, 2, 4, 5, 7, 3, 6)
# The small cases that tests/level_inventory.json runs at L2.
GPU_L2_CASES = [NO_SHARED_PREFIX_CASE, (1, 32, 8), (1, 128, 1)]
GPU_L2_NUM_HEADS = [(4, 4), (8, 2)]

GPU_PARAM_NAMES = (
    "batch_size",
    "beam_width",
    "seq_lens_and_common_prefix",
    "num_heads",
    "head_size",
    "dtype",
    "block_size",
    "soft_cap",
    "fa_version",
)
GpuCase = tuple[int, int, tuple[int, int, int], tuple[int, int], int, str, int, float | None, int]


def _gpu_cases() -> list[GpuCase]:
    """Return the CUDA cascade cases.

    Every (sequence case, head layout) pair runs every dtype, soft cap and FA
    version. Within one FA version the four dtype and soft cap rows take both
    corner shapes and two opposite mixed ones, rotating with the pair index; FA3
    is one step ahead, so a pair sees other mixed shapes there. CI cards without
    Hopper skip FA3, so the FA2 rows alone cover every shape and every
    combination of three parameters. The L2 cases are added unchanged.
    """
    cases: list[GpuCase] = []
    pairs = product(GPU_CASES, NUM_HEADS)
    for pair_index, (seq_lens, num_heads) in enumerate(pairs):
        for fa_index, fa_version in enumerate(GPU_FA_VERSIONS):
            mixed = GPU_MIXED_SHAPE_ORDER[(pair_index + fa_index) % len(GPU_MIXED_SHAPE_ORDER)]
            shapes = [GPU_SHAPES[0], GPU_SHAPES[-1], GPU_SHAPES[mixed], GPU_SHAPES[-1 - mixed]]
            variants = product(GPU_DTYPES, GPU_SOFT_CAPS)
            for variant_index, (dtype, soft_cap) in enumerate(variants):
                shape = shapes[(variant_index + pair_index) % len(shapes)]
                batch_size, beam_width, head_size, block_size = shape
                cases.append(
                    (
                        batch_size,
                        beam_width,
                        seq_lens,
                        num_heads,
                        head_size,
                        dtype,
                        block_size,
                        soft_cap,
                        fa_version,
                    )
                )
    batch_size, beam_width, head_size, block_size = GPU_SHAPES[0]
    for seq_lens, num_heads, dtype, fa_version in product(
        GPU_L2_CASES, GPU_L2_NUM_HEADS, GPU_DTYPES, GPU_FA_VERSIONS
    ):
        case = (
            batch_size,
            beam_width,
            seq_lens,
            num_heads,
            head_size,
            dtype,
            block_size,
            None,
            fa_version,
        )
        if case not in cases:
            cases.append(case)
    return cases


GPU_CASCADE_CASES = _gpu_cases()


def gpu_case_id(case: GpuCase) -> str:
    batch, beam, (queries, kv_len, suffix), (q_heads, kv_heads), head, dtype, block, cap, fa = case
    soft_cap = "nocap" if cap is None else f"cap{cap:g}"
    return (
        f"b{batch}-w{beam}-q{queries}kv{kv_len}s{suffix}-h{q_heads}x{kv_heads}-d{head}"
        f"-{dtype}-blk{block}-{soft_cap}-fa{fa}"
    )
