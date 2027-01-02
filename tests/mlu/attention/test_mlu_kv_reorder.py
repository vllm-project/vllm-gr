# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check MLU suffix KV bookkeeping with synthetic CPU tensors."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import Enum
from runpy import run_path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


class InferMode(Enum):
    DECODE_ONLY = 1
    PREFILL_ONLY = 2


class _MetadataBuilder:
    def build(self, common_prefix_len: int, metadata: object, fast_build: bool) -> object:
        return metadata


@dataclass(frozen=True)
class _Metadata:
    infer_mode: InferMode = InferMode.DECODE_ONLY
    num_reqs: int = 1
    num_actual_tokens: int = 1
    max_query_len: int = 1
    max_seq_len: int = 33
    causal: bool = True


def _attention_module(monkeypatch: pytest.MonkeyPatch, **ops: object) -> dict[str, Any]:
    vendor = ModuleType("vllm_mlu")
    setattr(vendor, "_mlu_ops", SimpleNamespace(**ops))
    attention = ModuleType("vllm_mlu.v1.attention.backends.tmo_flash_attn")
    setattr(attention, "TMOFlashAttentionBackend", object)
    setattr(attention, "TMOFlashAttentionImpl", object)
    setattr(attention, "TMOFlashAttentionMetadataBuilder", _MetadataBuilder)
    utils = ModuleType("vllm_mlu.v1.attention.backends.utils")
    setattr(utils, "MLUInferMode", InferMode)
    with monkeypatch.context() as context:
        context.setitem(sys.modules, utils.__name__, utils)
        context.setitem(sys.modules, vendor.__name__, vendor)
        context.setitem(sys.modules, attention.__name__, attention)
        return run_path(str(REPO_ROOT / "vllm_gr/v1/attention/backends/beam_attn_mlu.py"))


def _synthetic_pool(monkeypatch: pytest.MonkeyPatch) -> Any:
    namespace = _attention_module(monkeypatch)
    layers = {}
    for i in range(2):
        impl = namespace["MLUBeamAttentionImpl"]()
        impl.get_beam_prefix_cache = lambda layer: (layer.key, layer.value)
        layers[f"layer-{i}"] = SimpleNamespace(
            impl=impl,
            key=torch.full((3, 1, 4, 2), float(i + 1)),
            value=torch.full((3, 1, 4, 2), float(i + 3)),
        )
    return namespace["MLUBeamKVPool"](layers, width=4, max_prompt_length=12)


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


def test_cached_prefill_preserves_native_metadata_outside_gr_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    namespace = _attention_module(monkeypatch)
    builder = namespace["MLUBeamAttentionBackend"].get_builder_cls()()
    cached = _Metadata()
    cold = _Metadata(max_seq_len=1)
    multiple_queries = _Metadata(num_actual_tokens=2, max_query_len=2)
    assert builder.build(0, cached) is cached
    with namespace["mlu_beam_prefill"]():
        prepared = builder.build(0, cached)
        assert prepared.infer_mode is InferMode.PREFILL_ONLY
        assert not prepared.causal
        assert prepared.max_seq_len == 33
        assert builder.build(0, cold) is cold
        assert builder.build(0, multiple_queries) is multiple_queries
    assert builder.build(0, cached) is cached
    assert cached.infer_mode is InferMode.DECODE_ONLY
    assert cached.causal


@pytest.mark.parametrize("paged", [False, True])  # type: ignore[misc]
def test_decode_normalizes_prefix_and_private_tail_together(
    monkeypatch: pytest.MonkeyPatch, paged: bool
) -> None:
    def fake_flash_attention(*, out: torch.Tensor, **_: Any) -> torch.Tensor:
        return out.fill_(1.0)

    flash_attention = Mock(side_effect=fake_flash_attention)
    namespace = _attention_module(monkeypatch, flash_attention=flash_attention)
    impl = namespace["MLUBeamAttentionImpl"]()
    impl.num_heads = impl.num_kv_heads = 1
    impl.head_size = 2
    impl.scale = 1.0
    cache = torch.arange(16, dtype=torch.bfloat16).reshape(2, 1, 4, 2)
    impl.get_beam_prefix_cache = lambda layer: (cache, cache)
    layer = SimpleNamespace(layer_name="layer", impl=impl)
    layers = {layer.layer_name: layer}
    block_ids = torch.tensor([1, 0], dtype=torch.int32)
    if paged:
        pool = namespace["MLUPagedBeamKVPool"](layers, width=2, max_prompt_length=5)
        pool.prepare_prompt(block_ids, 5)
    else:
        pool = namespace["MLUBeamKVPool"](layers, width=2, max_prompt_length=5)
    inputs = torch.tensor([[[20, 21]], [[22, 23]]], dtype=torch.bfloat16)
    output = torch.empty_like(inputs)
    active = torch.tensor([True, False])
    with pool.decode(block_ids, 5, active, 1):
        result = impl.forward(layer, inputs, inputs, inputs, cache, None, output)
    torch.testing.assert_close(result, torch.tensor([[[1, 1]], [[0, 0]]], dtype=output.dtype))
    flash_attention.assert_called_once()
    call = flash_attention.call_args.kwargs
    assert call["return_lse"] is False
    assert call["max_seq_len_kv"] == 6
    assert call["cu_seq_lens_kv"].tolist() == [0, 6, 12]
    shared, tail = call["block_tables"][0].tolist()
    assert call["block_tables"][1, 0] == shared
    assert call["block_tables"][1, 1] != tail
    assert call["k"][shared, 0].tolist() == [[8, 9], [10, 11], [12, 13], [14, 15]]
    assert call["k"][tail, 0, :2].tolist() == [[0, 1], [20, 21]]
