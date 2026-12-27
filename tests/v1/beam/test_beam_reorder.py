# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check KV reorder against independent snapshots for arbitrary parent orders."""

from __future__ import annotations

import pytest
import torch

from vllm_gr.v1.beam.reorder import reorder_unshared_kv


class _Pool:
    def __init__(self, key: torch.Tensor, value: torch.Tensor) -> None:
        self.unshared_key = key
        self.unshared_value = value


@pytest.mark.parametrize(
    "parent",
    [
        torch.tensor([0, 1, 2, 3], dtype=torch.int32),  # identity
        torch.tensor([2, 0, 1, 3], dtype=torch.int32),  # permutation (unsorted)
        torch.tensor([0, 0, 1, 2], dtype=torch.int32),  # duplicated source
        torch.tensor([3, 1], dtype=torch.int32),  # shrink 4 -> 2
    ],
)  # type: ignore[misc]
def test_reorder_preserves_other_slots_and_future_steps(parent: torch.Tensor) -> None:
    shape = (2, 4, 2, 3, 8)  # slots, beams, KV heads, steps, head size
    generator = torch.Generator().manual_seed(10)
    pools = [
        _Pool(
            torch.randn(shape, dtype=torch.float16, generator=generator),
            torch.randn(shape, dtype=torch.float16, generator=generator),
        )
        for _ in range(2)
    ]
    slot, history_steps = 1, 2

    def expected_cache(cache: torch.Tensor) -> torch.Tensor:
        expected = cache.clone()
        history = cache[slot, :, :, :history_steps]
        expected[slot, : len(parent), :, :history_steps] = history.index_select(0, parent.long())
        return expected

    expected = [
        _Pool(expected_cache(p.unshared_key), expected_cache(p.unshared_value)) for p in pools
    ]
    reorder_unshared_kv(parent, slot, pools, decode_step=history_steps - 1)

    for pool, ref in zip(pools, expected, strict=True):
        torch.testing.assert_close(pool.unshared_key, ref.unshared_key, rtol=0, atol=0)
        torch.testing.assert_close(pool.unshared_value, ref.unshared_value, rtol=0, atol=0)


pytestmark = pytest.mark.cpu_test
