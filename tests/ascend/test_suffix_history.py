# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Device comparison against a separate gather. Also runs with TRITON_INTERPRET=1."""

from __future__ import annotations

import os

import pytest
import torch

from vllm_ascend_native.beam.sid_plan import compact_views, expansion

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("steps", [2, 3])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "layers,heads,batch,width,dtype",
    [
        (8, 1, 2, 32, torch.bfloat16),
        (7, 2, 1, 128, torch.bfloat16),
        (28, 8, 1, 32, torch.bfloat16),
        (9, 2, 2, 64, torch.float16),
        (9, 2, 2, 96, torch.float16),
        (9, 2, 2, 96, torch.bfloat16),
    ],
)
def test_suffix_matches_gather(
    steps: int, layers: int, heads: int, batch: int, width: int, dtype: torch.dtype
) -> None:
    if os.getenv("TRITON_INTERPRET") == "1":
        device = "cpu"
    else:
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Requires an Ascend device")
        device = "npu"
    pytest.importorskip("triton")
    from vllm_ascend_native.ops.triton.suffix_history import advance

    plan = expansion(layers, steps)
    shape = (2, layers, batch, width, heads, steps, 128)
    # Exactly representable payload, including repeated and reversed parents.
    store = torch.full(shape, float("nan"), device=device, dtype=dtype)
    views = compact_views(store, range(layers), plan)
    for live in range(1, steps):
        current = torch.randn(
            (2, layers, batch, width, heads, 1, 128), device=device, dtype=store.dtype
        )
        for i, (k, v) in views[live].items():
            k[..., live - 1 :, :].copy_(current[0, i])
            v[..., live - 1 :, :].copy_(current[1, i])
        before = torch.stack([torch.stack(kv) for kv in views[live].values()], dim=1)
        parents = torch.arange(width - 1, -1, -1, device=device).expand(batch, width).clone()
        parents[:, ::3] = 0
        if batch > 1:
            parents[-1].fill_(width - 1)
        idx = (parents + torch.arange(batch, device=device)[:, None] * width).reshape(-1)
        ref = before.flatten(2, 3).index_select(2, idx).view_as(before)
        advance(store, parents, live, plan)
        after = (
            store
            if live + 1 == steps
            else torch.stack([torch.stack(kv) for kv in views[live + 1].values()], dim=1)
        )
        assert torch.equal(after[..., :live, :], ref)
