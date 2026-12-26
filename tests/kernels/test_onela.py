# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Request-local GDN ancestry, native state slot order and forward bindings."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.qwen35_kv import qwen35_groups
from vllm_gr.ops.cuda.onela import ancestors
from vllm_gr.v1.beam.kv_layout import resolve_qwen35_layout
from vllm_gr.v1.worker.cuda.onela_backend import OneLABatch

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_ancestors_follow_forks_and_ignore_padding() -> None:
    parents = torch.tensor(
        [
            [[0, 0, 0, 0], [2, 2, 0, -1], [1, 2, 0, 99]],
            [[0, 0, 0, 0], [3, 1, 2, 2], [0, 0, 0, 3]],
        ],
        dtype=torch.int32,
    )
    active = torch.tensor([[True, True, True, False], [True, True, True, True]])
    assert ancestors(parents, active, []).shape == (0, 2, 4)
    history = ancestors(parents, active, [torch.ones_like(active), active])
    assert history.tolist() == [
        [[2, 0, 2, 0], [3, 3, 3, 2]],
        [[1, 2, 0, 0], [0, 0, 0, 3]],
    ]


@pytest.mark.parametrize("parent", [-1, 1, 2])  # type: ignore[misc]
def test_reject_missing_or_inactive_parent(parent: int) -> None:
    parents = torch.tensor([[[0, 0], [parent, -1]]])
    active = torch.tensor([[True, False]])
    with pytest.raises(RuntimeError, match="Invalid OneLA parent"):
        ancestors(parents, active, [active])


def test_snapshot_uses_layer_slots_before_request_reordering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    groups = qwen35_groups()
    names = resolve_qwen35_layout(groups).gdn_layers
    # Tiny state rows suffice to test binding independently of the packed CUDA operator.
    conv = torch.arange(4 * 3 * 5, dtype=torch.bfloat16).view(4, 3, 5)
    state = torch.arange(4, dtype=torch.float32).view(4, 1, 1, 1)
    layer = SimpleNamespace(
        kv_cache=(conv, state),
        activation="silu",
        enable_fused_gdn_spec_decode=False,
        gqa_interleaved_layout=False,
        beta_scale=1.0,
    )
    static = dict.fromkeys(names, layer)
    worker = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=static),
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
    )
    metadata = {
        name: SimpleNamespace(non_spec_state_indices_tensor=torch.tensor([1, 2 + i % 2]))
        for i, name in enumerate(names)
    }
    order = torch.tensor([1, 0])
    with pytest.raises(ValueError, match="Prefill slots"):
        OneLABatch(worker, {}, order)
    batch = OneLABatch(worker, metadata, order)
    conv.zero_()
    state.zero_()
    for i, name in enumerate(names):
        snapshot = batch.layers[name]
        assert snapshot.state.flatten().tolist() == [2 + i % 2, 1]
        assert snapshot.conv[:, 0, 0].tolist() == [(2 + i % 2) * 15, 15]

    ctx = SimpleNamespace(no_compile_layers=static)
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: ctx)
    owner = SimpleNamespace(
        bindings=(0, 1),
        state_rows=torch.tensor([1, 0]),
        execution_mask=torch.ones(8, dtype=torch.bool),
        beam=SimpleNamespace(state=SimpleNamespace(history_parent_ids=torch.zeros(2, 3, 4))),
    )
    with pytest.raises(RuntimeError, match="out of order"):
        batch.prepare(owner, 1, 3)
    batch.prepare(owner, 0, 3)
    batch.bind()
    assert ctx.no_compile_layers == batch.layers
    assert all(static[name] is layer for name in names)
    with pytest.raises(RuntimeError, match="Incomplete OneLA"):
        batch.finish()
