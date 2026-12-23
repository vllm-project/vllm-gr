# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check MLU suffix KV bookkeeping with synthetic CPU tensors."""

from __future__ import annotations

import sys
from runpy import run_path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _synthetic_pool(monkeypatch: pytest.MonkeyPatch) -> Any:
    vendor = ModuleType("vllm_mlu")
    setattr(vendor, "_mlu_ops", SimpleNamespace())
    attention = ModuleType("vllm_mlu.v1.attention.backends.tmo_flash_attn")
    setattr(attention, "TMOFlashAttentionBackend", object)
    setattr(attention, "TMOFlashAttentionImpl", object)
    with monkeypatch.context() as context:
        context.setitem(sys.modules, vendor.__name__, vendor)
        context.setitem(sys.modules, attention.__name__, attention)
        namespace = run_path(str(REPO_ROOT / "vllm_gr/v1/attention/backends/beam_attn_mlu.py"))

    layers = {}
    for i in range(2):
        impl = namespace["MLUBeamAttentionImpl"]()
        impl.get_beam_prefix_cache = lambda layer: (layer.key, layer.value)
        layers[f"layer-{i}"] = SimpleNamespace(
            impl=impl,
            key=torch.full((3, 1, 4, 2), float(i + 1)),
            value=torch.full((3, 1, 4, 2), float(i + 3)),
        )
    return namespace["MLUBeamKVPool"](layers, width=4)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("parents", "active"),
    [
        ([0, 0, 2, 2], [True, True, True, True]),
        ([3, 1, 0, 2], [True, True, True, True]),
        ([3, 99, 0, -1], [True, False, True, False]),
    ],
    ids=("repeated", "permuted", "inactive"),
)
def test_mlu_reorder_copies_snapshot_and_reset_keeps_paged_prefix(
    monkeypatch: pytest.MonkeyPatch, parents: list[int], active: list[bool]
) -> None:
    pool = _synthetic_pool(monkeypatch)
    snapshots = []
    for i, layer in enumerate(pool._layers.values()):
        suffix = layer.suffix
        values = torch.arange(suffix.numel(), dtype=suffix.dtype).reshape_as(suffix)
        suffix.copy_(values + 100 * i + 1)
        snapshots.append((suffix.clone(), layer.paged_key.clone(), layer.paged_value.clone()))

    pool.reorder(torch.tensor(parents, dtype=torch.int32), torch.tensor(active))

    for layer, (before, _, _) in zip(pool._layers.values(), snapshots, strict=True):
        expected = torch.stack(
            [
                before[:, parent] if valid else torch.zeros_like(before[:, 0])
                for parent, valid in zip(parents, active, strict=True)
            ],
            dim=1,
        )
        torch.testing.assert_close(layer.suffix, expected, rtol=0, atol=0)

    pool.reset()
    for layer, (_, key, value) in zip(pool._layers.values(), snapshots, strict=True):
        assert torch.count_nonzero(layer.suffix).item() == 0
        torch.testing.assert_close(layer.paged_key, key, rtol=0, atol=0)
        torch.testing.assert_close(layer.paged_value, value, rtol=0, atol=0)
