# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU checks for the fixed-shape hybrid graph lifecycle."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.platforms.npu.attention import AscendAttentionMetadata, BeamDecodeMetadata
from vllm_gr.platforms.npu.beam_runner import AscendBeamExecution
from vllm_gr.platforms.npu.qwen35.graph import Qwen35Graphs
from vllm_gr.v1.worker import prefill_graph_common

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _last_layer() -> SimpleNamespace:
    return SimpleNamespace(
        layer_type="full_attention",
        layer_scale=False,
        use_attn_reduce_scatter_for_moe=False,
        self_attn=SimpleNamespace(
            attn_output_gate=True,
            qkv_proj=SimpleNamespace(bias=None),
            attn=SimpleNamespace(layer_name="last"),
        ),
    )


def _manager(
    monkeypatch: pytest.MonkeyPatch,
    buckets: tuple[int, ...] = (256,),
    width: int = 8,
    last: SimpleNamespace | None = None,
    key_heads: int = 16,
) -> Qwen35Graphs:
    monkeypatch.setattr(prefill_graph_common, "get_default_buckets", lambda _: list(buckets))
    layer = SimpleNamespace(
        state=None,
        parents=None,
        delta_step=None,
        num_k_heads=key_heads,
        num_v_heads=2 * key_heads,
        head_k_dim=128,
        head_v_dim=128,
    )

    def clear() -> None:
        layer.state = layer.parents = None

    model = SimpleNamespace(
        model=SimpleNamespace(layers=[_last_layer() if last is None else last]),
        modules=lambda: (),
        gdn_layers=(layer,),
        clear_gdn_state=Mock(side_effect=clear),
        reorder_gdn_state=Mock(),
    )
    runner = SimpleNamespace(
        model=model,
        get_model=lambda: model,
        device="cpu",
        synchronize=Mock(),
        requests={},
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(block_size=128),
            model_config=SimpleNamespace(max_model_len=1024),
            scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=1024),
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
            quant_config=None,
        ),
    )
    gr = SimpleNamespace(
        beam_max_decode_steps=3,
        beam_graph_active=True,
        beam_graph_widths=(width,),
        beam_max_width=width,
        beam_sid_stage_vocab=False,
        deployment=SimpleNamespace(
            beam_batch_sizes=(1,),
            prefill_kv_bound=None,
            prefill_graph_enabled=True,
            npu_bsnd_capture_specs="",
        ),
    )
    manager = Qwen35Graphs(runner, gr, {})
    runner.graph_manager = manager
    return manager


def _entries(manager: Qwen35Graphs) -> AscendAttentionMetadata:
    table = torch.zeros((1, 2), dtype=torch.int32)
    slots = torch.arange(manager.prompt_len)
    prefill = AscendAttentionMetadata((0, manager.prompt_len), (manager.prompt_len,), table, slots)
    bank = SimpleNamespace(caches={})
    for step in range(-1, manager.steps):
        size = manager.prompt_len if step == -1 else manager.width
        entry = SimpleNamespace(
            ids=torch.empty(size, dtype=torch.long),
            positions=torch.empty(size, dtype=torch.long),
            output=torch.zeros(size, 1),
            graph=Mock(),
        )
        manager._states[step] = ((torch.tensor([step]), torch.tensor([step])),)
        if step == -1:
            entry.slots = slots.clone()
            entry.block_table = table.clone()
            manager.prefill["TND", manager.prompt_len, 0] = entry
        else:
            entry.metadata = BeamDecodeMetadata(
                table.clone(), torch.tensor([manager.prompt_len]), bank.caches, step
            )
            entry.suffix_bank = bank
            manager._parents[step] = torch.empty(size, dtype=torch.long)
            manager.decode[1, size, step] = entry
    return prefill


@pytest.mark.parametrize("after", [-1, 0])  # type: ignore[misc]
def test_retire_then_start_new_graph_session(monkeypatch: pytest.MonkeyPatch, after: int) -> None:
    manager = _manager(monkeypatch)
    prefill = _entries(manager)
    runner = manager.runner
    execution = AscendBeamExecution(runner, manager.gr, {})
    layer = manager.layers[0]
    ids = torch.arange(manager.prompt_len)
    manager.replay(ids, ids, prefill)
    if after == 0:
        layer.parents = torch.zeros(manager.width, dtype=torch.long)
        inputs = torch.arange(manager.width)
        manager.replay(inputs, inputs, manager.decode[1, manager.width, 0].metadata)
    assert manager.expect == after + 1
    assert layer.state is manager._states[after][0]

    # A failed fence must not release or rebind live state.
    runner.synchronize.side_effect = RuntimeError("fence failed")
    with pytest.raises(RuntimeError, match="fence failed"):
        execution._release()
    assert manager.expect == after + 1
    runner.model.clear_gdn_state.assert_not_called()
    runner.synchronize.side_effect = None
    execution._release()
    runner.model.clear_gdn_state.assert_called_once_with()
    assert layer.state is layer.parents is None
    assert manager.expect == -1
    manager.replay(ids + 1, ids, prefill)
    assert manager.replays["TND"] == 2
    assert manager.expect == 0
    assert layer.state is manager._states[-1][0]
    assert torch.equal(manager.prefill["TND", manager.prompt_len, 0].ids, ids + 1)


@pytest.mark.parametrize(  # type: ignore[misc]
    "width,key_heads,enabled", [(128, 16, True), (128, 8, False), (64, 16, False)]
)
def test_gdn_layout_and_capture_scope(
    monkeypatch: pytest.MonkeyPatch, width: int, key_heads: int, enabled: bool
) -> None:
    from vllm_gr.platforms.npu.acl_graph import AscendGraphManager

    manager = _manager(monkeypatch, width=width, key_heads=key_heads)
    assert manager.startup_plan_factors()["incremental_gdn"] is enabled
    assert manager.status()["incremental_gdn"] is enabled
    _entries(manager)
    layer = manager.layers[0]

    def capture(_manager: object, _entry: object, meta: BeamDecodeMetadata) -> None:
        step = meta.decode_step
        assert layer.delta_step == (step if enabled else None)
        assert layer.state is manager._states[step - 1][0]
        assert layer.parents is manager._parents[step]
        if step == 1:
            raise RuntimeError("interrupted capture")
        layer.native_conv_calls = meta.native_fia_calls = 1
        layer.state = (torch.zeros(1), torch.ones(1))

    monkeypatch.setattr(AscendGraphManager, "_capture", capture)
    first, last = (manager.decode[1, width, i] for i in range(2))
    manager._capture(first, first.metadata)
    assert layer.delta_step is None
    with pytest.raises(RuntimeError, match="interrupted capture"):
        manager._capture(last, last.metadata)
    assert layer.delta_step is None


def test_graph_geometry_and_cursor_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="one exact TND bucket"):
        _manager(monkeypatch, buckets=(128, 256))
    assert _manager(monkeypatch, buckets=(64,)).prefill_tail == 0
    manager = _manager(monkeypatch)
    assert manager.prefill_tail == 128
    assert manager.startup_plan_factors()["prefill_tail"] == 128
    assert manager.status()["decode_mode"] == "fia"
    prefill = _entries(manager)
    ids = torch.arange(manager.prompt_len)
    with pytest.raises(RuntimeError, match="exactly 256"):
        manager.replay(ids[:-1], ids[:-1], prefill)
    with pytest.raises(ValueError, match="Wrong suffix shape"):
        manager.decode_bank(1, manager.width + 1, manager.steps)
    assert manager.replays["TND"] == 0
    manager.replay(ids, ids, prefill)
    with pytest.raises(RuntimeError, match="Expected step 0"):
        manager.replay(ids, ids, prefill)
    for step in range(manager.steps):
        layer = manager.layers[0]
        layer.parents = torch.zeros(manager.width, dtype=torch.long)
        inputs = torch.arange(manager.width)
        manager.replay(inputs, inputs, manager.decode[1, manager.width, step].metadata)
        assert layer.state is manager._states[step][0]
        assert layer.parents is None
    assert manager.expect == -1
    assert manager.per_step == [1, 1]


@pytest.mark.parametrize(  # type: ignore[misc]
    "variant", ["gdn", "layer_scale", "reduce_scatter", "no_gate", "bias"]
)
def test_full_prefill_for_unsupported_tail(monkeypatch: pytest.MonkeyPatch, variant: str) -> None:
    from vllm_gr.platforms.npu.acl_graph import AscendGraphManager, PrefillGraph

    last = _last_layer()
    if variant == "gdn":
        last = SimpleNamespace(layer_type="linear_attention")
    elif variant == "layer_scale":
        last.layer_scale = True
    elif variant == "reduce_scatter":
        last.use_attn_reduce_scatter_for_moe = True
    elif variant == "no_gate":
        last.self_attn.attn_output_gate = False
    else:
        last.self_attn.qkv_proj.bias = torch.zeros(1)

    manager = _manager(monkeypatch, last=last)
    assert manager.prefill_tail == 0
    assert manager.startup_plan_factors()["prefill_tail"] == 0
    entry = Mock(spec=PrefillGraph)
    entry.graph = Mock()
    metadata = SimpleNamespace()
    layer = manager.layers[0]

    def capture(*args: object) -> None:
        assert manager.runner.model.model.layers[-1] is last
        assert not hasattr(metadata, "tail_layer")
        entry.output = torch.zeros(manager.prompt_len, 1)
        layer.state = (torch.zeros(1), torch.zeros(1))
        layer.native_conv_calls = metadata.native_fia_calls = 1

    monkeypatch.setattr(AscendGraphManager, "_capture", capture)
    manager._capture(entry, metadata)
    assert entry.output.size(0) == manager.prompt_len
    assert manager._states[-1][0] is layer.state
    entry.graph.replay.assert_called_once_with()


def test_prefill_capture_failure_restores_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.acl_graph import AscendGraphManager, PrefillGraph
    from vllm_gr.platforms.npu.qwen35.attention import PrefillTailLayer

    manager = _manager(monkeypatch)
    model = manager.runner.model
    layer = model.model.layers[-1]

    def fail(*args: object) -> None:
        assert isinstance(model.model.layers[-1], PrefillTailLayer)
        raise RuntimeError("capture failed")

    monkeypatch.setattr(AscendGraphManager, "_capture", fail)
    with pytest.raises(RuntimeError, match="capture failed"):
        manager._capture(Mock(spec=PrefillGraph), SimpleNamespace())
    assert model.model.layers[-1] is layer
