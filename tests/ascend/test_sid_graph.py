# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Short graph identity, reset, and fallback checks on host tensors."""

from __future__ import annotations

from dataclasses import replace
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch

if TYPE_CHECKING:
    from vllm_ascend_native.attention.metadata import BeamDecodeMetadata
    from vllm_ascend_native.graph.decode import DecodeGraph
    from vllm_ascend_native.graph.manager import AscendGraphManager

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("last", [False, True])  # type: ignore[misc]
def test_default_xllm_decision_leaves_trie_history_to_standard_beam(last: bool) -> None:
    from tests.helpers.gr_config import fixed_beam_mapping
    from vllm_ascend_native.ops.xllm.beam import supports_xllm_beam
    from vllm_gr.config.models import TRIE_TABLE_FORMAT, ConstraintBackendKind
    from vllm_gr.config.parser import gr_config_from_mapping
    from vllm_gr.platforms.npu.gr.options import use_xllm_decision

    gr = gr_config_from_mapping(fixed_beam_mapping("/tmp/catalog.safetensors"))
    assert gr.constraint.table is not None
    table = replace(
        gr.constraint.table, format=TRIE_TABLE_FORMAT, backend=ConstraintBackendKind.PLATFORM
    )
    trie = replace(gr, constraint=replace(gr.constraint, table=table))
    args = (4, 64, 64, (64,) * 3, (64,) * 3, 64)
    assert not supports_xllm_beam(
        use_xllm_decision(trie), *args, is_last=last, suffix_shape=(8, 2, 128)
    )
    assert supports_xllm_beam(use_xllm_decision(gr), *args, is_last=last, suffix_shape=(8, 2, 128))


def _manager(
    steps: int, *, enabled: bool = True, widths: tuple[int, ...] | None = None
) -> tuple[ModuleType, AscendGraphManager]:
    pytest.importorskip("vllm")
    from vllm_ascend_native.graph import manager as m

    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.cols = 2
    manager.steps = steps
    manager.misses = 0
    manager.options = {}
    manager.device = torch.device("cpu")
    manager.sid_widths = (widths or (32,) * (steps + 1)) if enabled else None
    manager.runner = SimpleNamespace(
        kv_cache=SimpleNamespace(
            caches={f"layer{i}": torch.empty(2, 1, 1, 1, 128) for i in range(9)}
        ),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=512)),
        get_model=lambda: SimpleNamespace(modules=lambda: []),
    )
    manager.replays = {"decode": 0}
    manager.decode = {}
    manager.prefill = {}
    manager.piecewise = None
    manager._static_kernel_initialized = False

    def capture(entry: DecodeGraph, md: BeamDecodeMetadata) -> None:
        # The full-capacity graph may bind attention even without shorter views.
        binding = m.active_decode()
        assert (binding is not None) == enabled
        if binding is not None:
            assert binding.metadata is md
        entry.graph = Mock()
        entry.output = torch.tensor([md.suffix_caches["layer0"][0].shape[-2]])

    manager._capture = capture
    return m, manager


@pytest.mark.parametrize(  # type: ignore[misc]
    "enabled,widths", [(False, None), (True, (32, 16, 32)), (True, (32, 32))]
)
def test_full_bank_without_short_graphs(enabled: bool, widths: tuple[int, ...] | None) -> None:
    _, manager = _manager(2, enabled=enabled, widths=widths)
    manager._capture_decode(1, 32)
    entry = manager.decode[1, 32]
    assert entry.ready and not entry.shorter and entry.suffix_bank.compact is None


@pytest.mark.parametrize("steps,width", [(3, 16), (4, 64)])  # type: ignore[misc]
def test_attention_binding_without_compact_history(steps: int, width: int) -> None:
    m, manager = _manager(steps, widths=(width,) * (steps + 1))
    manager._capture_decode(1, width)
    entry = manager.decode[1, width]
    assert entry.ready and not entry.shorter and entry.suffix_bank.compact is None
    assert m.active_decode() is None


@pytest.mark.parametrize("steps", [2, 3])  # type: ignore[misc]
def test_short_graph_identity(steps: int) -> None:
    m, manager = _manager(steps)
    modules = Mock(return_value=[])
    manager.runner.get_model = lambda: SimpleNamespace(modules=modules)
    manager._capture_decode(1, 32)
    modules.assert_called_once_with()
    entry = manager.decode[1, 32]
    bank = entry.suffix_bank
    assert len(entry.shorter) == steps - 1
    assert bank.compact is not None
    assert bank.history_for(steps + 1, None, None) is bank.compact
    assert bank.history_for(steps + 1, None, (32, 16)) is None
    assert bank.history_for(steps + 1, (32, 16), None) is None
    assert bank.history_for(steps, None, None) is None
    inputs = torch.arange(32)
    for i in range(steps):
        md = m.BeamDecodeMetadata(
            torch.zeros(1, 1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            bank.compact.views.get(i + 1, bank.caches),
            i,
        )
        assert manager._replay_decode(inputs, inputs, md).item() == i + 1
        assert entry.metadata.step_tensor.item() == i + 1
        md.suffix_caches = dict(md.suffix_caches)
        assert manager._replay_decode(inputs, inputs, md) is None
    assert manager.misses == steps
    manager._reset_graphs()
    for g in [entry, *entry.shorter.values()]:
        g.graph.replay.assert_called_once()
        g.graph.reset.assert_called_once()
