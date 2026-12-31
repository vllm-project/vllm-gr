# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Suffix layout, scheduling and per-capture ownership on the host."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend_native.beam.sid_plan import (
    compact_views,
    expansion,
    fixed_schedule,
    history_tile,
    plan_for_bank,
)
from vllm_ascend_native.graph.sid_capture import (
    DecodeBindings,
    active_decode,
    bind_decode,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("steps", [2, 3])  # type: ignore[misc]
def test_disjoint_expansion(steps: int) -> None:
    for layers in range(1, 161):
        plan = expansion(layers, steps)
        if plan is None:
            assert layers < 4
            continue
        planes = layers * 2
        cursor = 0
        for lo, hi in plan.bands:
            assert cursor == lo < hi and steps * hi <= planes + (steps - 1) * lo
            cursor = hi
        assert cursor + plan.tail == planes
        assert plan.tail * (steps - 1) <= cursor
        if layers == 28:
            assert plan.tail == (7 if steps == 2 else 8)


@pytest.mark.parametrize("steps", [2, 3])  # type: ignore[misc]
@pytest.mark.parametrize("layers,heads", [(6, 1), (11, 3), (28, 8), (36, 4)])  # type: ignore[misc]
def test_one_bank_with_dynamic_geometry(steps: int, layers: int, heads: int) -> None:
    shape = (2, layers, 1, 32, heads, steps, 128)
    assert plan_for_bank(shape) is not None
    bank = torch.empty(shape, dtype=torch.bfloat16)
    names = tuple(range(layers))
    views = compact_views(bank, names, expansion(layers, steps))
    for live, by_layer in views.items():
        for layer in names:
            k, v = by_layer[layer]
            assert k.shape == v.shape == (1, 32, heads, live, 128)
            assert k.is_contiguous() and v.is_contiguous()
            assert (
                k.untyped_storage().data_ptr() == v.untyped_storage().data_ptr() == bank.data_ptr()
            )
            assert k.data_ptr() != v.data_ptr()
    if steps == 3:
        assert views[1][0][0].storage_offset() == 0
    assert views[steps - 1][0][0].storage_offset() == bank.numel() // steps


@pytest.mark.parametrize(  # type: ignore[misc]
    "width,tile", [(32, 32), (64, 64), (96, 32), (128, 64), (160, 32), (256, 64)]
)
def test_history_tiles_cover_the_entire_beam(width: int, tile: int) -> None:
    assert history_tile(width, live=1) == 32
    assert history_tile(width, live=2) == tile
    assert width % tile == 0
    assert plan_for_bank((2, 12, 1, width, 4, 3, 128)) is not None


def test_unsupported_schedule_and_geometry() -> None:
    assert fixed_schedule(32, None, None)
    assert fixed_schedule(32, (32, 32), (32, 32))
    assert not fixed_schedule(32, (32, 16), None)
    assert not fixed_schedule(128, None, (128, 32))
    for shape in [
        (2, 28, 1, 32, 8, 3, 64),
        (2, 28, 1, 16, 8, 3, 128),
        (2, 28, 1, 0, 8, 3, 128),
        (2, 28, 1, 97, 8, 3, 128),
        (2, 28, 1, 128, 8, 4, 128),
        (2, 28, 65536, 128, 8, 3, 128),
        (2, 28, 1, 32, 0, 3, 128),
    ]:
        assert plan_for_bank(shape) is None


def test_binding_restored_on_error() -> None:
    assert active_decode() is None
    model = SimpleNamespace(modules=lambda: [])
    with pytest.raises(RuntimeError, match="injected"):
        with bind_decode(DecodeBindings.from_model(model, None)):
            assert active_decode() is not None
            with bind_decode(None):
                assert active_decode() is None
            assert active_decode() is not None
            raise RuntimeError("injected")
    assert active_decode() is None


def test_unambiguous_bindings() -> None:
    q, k = torch.ones(128), torch.ones(128)
    layer = SimpleNamespace(
        attn=SimpleNamespace(layer_name="a"),
        q_norm=SimpleNamespace(weight=q),
        k_norm=SimpleNamespace(weight=k),
    )
    shape = (1, 32, 4, 2, 128)
    md = SimpleNamespace(
        suffix_caches={"a": (torch.empty(shape), torch.empty(shape))},
        step_tensor=torch.ones(1, dtype=torch.int32),
        beam_slots=torch.zeros(1, dtype=torch.int32),
    )
    x = torch.empty(32, 1536)
    bindings = DecodeBindings.from_model(SimpleNamespace(modules=lambda: [layer]), md)
    assert bindings.destination(q, k, x, 512)[0] == "a"
    assert bindings.destination(q, k, x, 1024) is None
    ambiguous = DecodeBindings.from_model(SimpleNamespace(modules=lambda: [layer, layer]), md)
    assert ambiguous.destination(q, k, x, 512) is None


def test_binding_requires_a_fresh_matching_producer() -> None:
    bindings = DecodeBindings.from_model(SimpleNamespace(modules=lambda: []), None)
    q, k, v = (torch.empty(2, 2) for _ in range(3))
    bindings.record("a", q, k, v)
    assert not bindings.consume("b", q, k, v)
    assert bindings.consume("a", q, k, v)
    assert not bindings.consume("a", q, k, v)
    bindings.record("a", q, k, v)
    bindings.start_capture()
    assert not bindings.hits
    assert not bindings.consume("a", q, k, v)
    for other in (k.clone(), k.T):
        bindings.record("a", q, k, v)
        assert not bindings.consume("a", q, other, v)
        assert not bindings.consume("a", q, k, v)


@pytest.mark.parametrize(  # type: ignore[misc]
    "depth,step,degree,expected",
    [
        (3, 1, 128, True),
        (4, 1, 129, False),
        (4, 0, 129, True),
        (5, 0, 128, False),
    ],
)
def test_narrow_selector_checks_only_visited_levels(
    depth: int, step: int, degree: int, expected: bool
) -> None:
    from vllm_gr.platforms.npu.gr.beam.constraints import _supports_narrow_trie

    levels = [(None, None, torch.empty(degree if i == 1 else 32)) for i in range(depth)]
    md = SimpleNamespace(current_step=step, top_k=256)
    logits = SimpleNamespace(device=SimpleNamespace(type="npu"), numel=lambda: 32 * 128)
    assert _supports_narrow_trie(logits, md, levels) is expected
    assert not _supports_narrow_trie(torch.empty(32, 128), md, levels)
