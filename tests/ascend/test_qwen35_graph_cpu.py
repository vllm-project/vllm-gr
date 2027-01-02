# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU checks for the fixed-shape hybrid graph lifecycle."""

from __future__ import annotations

import sys
import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ascend.test_qwen35_admission import _dense_config, _graph_plan
from vllm_gr.config.models import GRConfig
from vllm_gr.platforms.npu.acl_graph import AscendGraphManager, DecodeGraph, PrefillGraph
from vllm_gr.platforms.npu.attention import AscendAttentionMetadata, BeamDecodeMetadata
from vllm_gr.platforms.npu.beam_runner import AscendBeamExecution
from vllm_gr.platforms.npu.qwen35.attention import can_pack_gqa_cache
from vllm_gr.platforms.npu.qwen35.graph import Qwen35Graphs

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _manager(
    monkeypatch: pytest.MonkeyPatch,
    buckets: tuple[int, ...] = (256,),
    width: int = 8,
    incremental: bool = False,
    gdn_layers: tuple[SimpleNamespace, ...] = (),
    plan: GRConfig | None = None,
    budget: int = 1024,
) -> Qwen35Graphs:
    gr = plan or _graph_plan((width,) * 3, (width,) * 3, buckets[0])
    config = _dense_config()
    config.model_config.max_model_len = 1024
    config.model_config.enforce_eager = False
    config.scheduler_config.max_num_batched_tokens = budget
    config.cache_config.block_size = 128
    config.quant_config = None
    if len(buckets) > 1:
        gr = replace(gr, deployment=replace(gr.deployment, prefill_token_buckets=buckets))
    gr.write_to_vllm_config(config)
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    monkeypatch.setattr(AscendGraphManager, "_capture", _record)
    if not gdn_layers:
        gdn_layers = (_layer(incremental=incremental, direct=False),)

    def clear() -> None:
        for layer in gdn_layers:
            layer.state = layer.parents = None

    model = SimpleNamespace(
        modules=lambda: (),
        gdn_layers=gdn_layers,
        delta_decode=Mock() if incremental else None,
        clear_gdn_state=Mock(side_effect=clear),
        reorder_gdn_state=Mock(),
    )
    runner = SimpleNamespace(
        model=model,
        get_model=lambda: model,
        device="cpu",
        synchronize=Mock(),
        requests={},
        _mask=lambda: None,
        kv_cache=SimpleNamespace(
            num_blocks=2, block_size=128, caches={"layer": torch.empty(2, 2, 128, 1, 4)}
        ),
        vllm_config=config,
    )
    manager = Qwen35Graphs(runner, gr, {})
    runner.graph_manager = manager
    return manager


def _record(
    manager: Qwen35Graphs,
    entry: PrefillGraph | DecodeGraph,
    meta: AscendAttentionMetadata | BeamDecodeMetadata,
) -> None:
    """Stub only device recording. Startup owns the real banks, parents and scratch."""
    entry.graph = Mock()
    entry.output = torch.zeros(entry.ids.numel(), 1)
    meta.native_fia_calls = 1
    layer = manager.layers[0]
    layer.native_conv_calls += 1
    if isinstance(meta, AscendAttentionMetadata):
        layer.state = (torch.zeros(1, 3, 2), torch.zeros(1))
        return

    def _check_unbound() -> None:
        # The startup probe runs after each capture, before the next stage binds.
        assert layer.delta_step is layer.terminal_conv_scratch is None

    entry.graph.replay.side_effect = _check_unbound
    step = meta.decode_step
    width = manager.input_widths[step]
    assert layer.state is manager._states[step - 1][0]
    assert layer.parents is manager._parents[step] and layer.parents.shape == (width,)
    assert layer.delta_step == (step if manager.incremental_gdn else None)
    if manager.incremental_gdn and step == 1:
        assert layer.state[0].size(0) == manager.input_widths[0]
        assert layer.terminal_conv_scratch.shape == (width, 3, 2)
        assert layer.terminal_conv_scratch is not layer.state[0]
        layer.conv_scratch_calls += 1
        layer.state = None
    else:
        delta = SimpleNamespace(
            key=torch.zeros(width, 1), update=torch.zeros(width, 1), log_decay=torch.zeros(width, 1)
        )
        layer.state = (torch.zeros(width, 3, 2), delta)


def _prompt(manager: Qwen35Graphs) -> AscendAttentionMetadata:
    length = manager.prompt_len
    table = torch.zeros(1, manager.prompt_pages, dtype=torch.int32)
    return AscendAttentionMetadata((0, length), (length,), table, torch.arange(length))


@pytest.mark.parametrize(  # type: ignore[misc]
    "pages,pack", [(0, False), (32767, True), (32768, False)]
)
def test_gqa_cache_dispatch(monkeypatch: pytest.MonkeyPatch, pages: int, pack: bool) -> None:
    manager = _manager(monkeypatch, width=128)
    # reserved_bytes() uses only scratch pages. Real capture counts those too.
    manager.runner.kv_cache.num_blocks = max(0, pages - manager.extra_blocks)
    cache = torch.empty(
        2, pages or manager.extra_blocks, 128, 2, 256, device="meta", dtype=torch.bfloat16
    )
    assert manager.capture_startup()
    assert len(manager.decode) == 2
    for entry in manager.decode.values():
        assert can_pack_gqa_cache(cache, profiling=entry.metadata.kv_cache_profiling) is pack


@pytest.mark.parametrize("failure", ["incomplete", "probe failed"])  # type: ignore[misc]
def test_failed_capture_is_private_until_retry(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    manager = _manager(monkeypatch, buckets=(128,))
    runner = manager.runner

    def record(
        owner: Qwen35Graphs,
        entry: PrefillGraph | DecodeGraph,
        meta: AscendAttentionMetadata | BeamDecodeMetadata,
    ) -> None:
        _record(owner, entry, meta)
        if failure and isinstance(meta, BeamDecodeMetadata) and meta.decode_step == 1:
            runner.synchronize.side_effect = RuntimeError("fence failed")
            if failure == "incomplete":
                entry.output = None
            else:
                entry.graph.replay.side_effect = RuntimeError(failure)

    monkeypatch.setattr(AscendGraphManager, "_capture", record)
    with pytest.raises(RuntimeError, match=failure) as error:
        manager.capture_startup()
    assert "fence failed" in str(error.value.__notes__)
    prompt = manager.prefill["TND", manager.prompt_len, 0]
    last = manager.decode[1, manager.width, 1]
    assert last.ready == (failure == "probe failed")
    assert not manager.captured
    status = manager.status()
    assert status["mode"] == "eager"
    assert not status["decode_shapes"] and not status["prefill_shapes"]
    assert not status["gr_prefill_captures"] and not status["gr_prefill_kv_bounds"]
    assert not status["capture_stats"]
    ids = torch.arange(manager.prompt_len)
    prefill = _prompt(manager)
    with pytest.raises(RuntimeError, match="incomplete"):
        manager.decode_bank(1, manager.width, manager.steps)
    with pytest.raises(RuntimeError, match="incomplete"):
        manager.replay(ids, ids, prefill)
    prompt.graph.replay.assert_called_once_with()  # Only the capture probe.
    prompt.graph.reset.assert_not_called()
    assert manager.expect == -1 and manager.replays["TND"] == 0

    failure = ""
    runner.synchronize.side_effect = None
    assert manager.capture_startup()
    prompt.graph.reset.assert_called_once_with()
    last.graph.reset.assert_called_once_with()
    assert manager.status()["decode_shapes"] == [(1, manager.width)]
    bank = manager.decode_bank(1, manager.width, manager.steps)
    assert bank is manager.decode[1, manager.width, 1].suffix_bank
    manager.replay(ids, ids, prefill)
    assert manager.expect == 0


@pytest.mark.parametrize("after", [-1, 0])  # type: ignore[misc]
def test_retire_then_start_new_graph_session(monkeypatch: pytest.MonkeyPatch, after: int) -> None:
    manager = _manager(monkeypatch)
    assert manager.capture_startup()
    prefill = _prompt(manager)
    runner = manager.runner
    runner.model.clear_gdn_state.reset_mock()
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
    "width,enabled", [(128, True), (128, False), (64, True), (64, False)]
)
def test_gdn_layout_and_capture_scope(
    monkeypatch: pytest.MonkeyPatch, width: int, enabled: bool
) -> None:
    manager = _manager(monkeypatch, width=width, incremental=enabled)
    assert manager.startup_plan_factors()["incremental_gdn"] is enabled
    assert manager.status()["incremental_gdn"] is enabled
    assert manager.startup_plan_factors()["prefill_z_overlap"] is enabled
    layer = manager.layers[0]

    def interrupt(
        owner: Qwen35Graphs,
        entry: PrefillGraph | DecodeGraph,
        meta: AscendAttentionMetadata | BeamDecodeMetadata,
    ) -> None:
        _record(owner, entry, meta)
        if isinstance(meta, BeamDecodeMetadata) and meta.decode_step == 1:
            raise RuntimeError("interrupted capture")

    monkeypatch.setattr(AscendGraphManager, "_capture", interrupt)
    with pytest.raises(RuntimeError, match="interrupted capture"):
        manager.capture_startup()
    assert layer.delta_step is layer.terminal_conv_scratch is None


def test_graph_geometry_and_cursor_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="one exact TND bucket"):
        _manager(monkeypatch, buckets=(128, 256))
    manager = _manager(monkeypatch)
    assert manager.status()["decode_mode"] == "fia"
    assert manager.capture_startup()
    prefill = _prompt(manager)
    ids = torch.arange(manager.prompt_len)
    with pytest.raises(RuntimeError, match="exactly 256"):
        manager.replay(ids[:-1], ids[:-1], prefill)
    with pytest.raises(ValueError, match="Wrong suffix shape"):
        manager.decode_bank(1, manager.width + 1, manager.steps)
    for table in (None, torch.zeros(1, 1), torch.zeros(2, 2), torch.zeros(1, manager.cols + 1)):
        with pytest.raises(ValueError, match="prefix table"):
            manager.replay(ids, ids, replace(prefill, block_table=table))
    with pytest.raises(ValueError, match="positions"):
        manager.replay(ids, ids[:1], prefill)
    with pytest.raises(ValueError, match="slot mapping"):
        manager.replay(ids, ids, replace(prefill, slot_mapping=ids[:1]))
    assert manager.replays["TND"] == 0
    manager.replay(ids, ids, prefill)
    with pytest.raises(RuntimeError, match="Expected step 0"):
        manager.replay(ids, ids, prefill)
    for step in range(manager.steps):
        layer = manager.layers[0]
        layer.parents = torch.zeros(manager.width, dtype=torch.long)
        inputs = torch.arange(manager.width)
        metadata = manager.decode[1, manager.width, step].metadata
        short = metadata.block_table[:, :1]
        with pytest.raises(ValueError, match="prefix table"):
            manager.replay(inputs, inputs, replace(metadata, block_table=short))
        with pytest.raises(RuntimeError, match="decode geometry"):
            manager.replay(inputs, inputs, replace(metadata, prefix_lens=torch.zeros(2)))
        with pytest.raises(RuntimeError, match="decode geometry"):
            manager.replay(inputs, inputs, replace(metadata, fixed_prefix=manager.prompt_len - 1))
        assert manager.expect == step and manager.per_step[step] == 0
        manager.replay(inputs, inputs, metadata)
        assert layer.state is manager._states[step][0]
        assert layer.parents is None
    assert manager.expect == -1
    assert manager.per_step == [1, 1]


@pytest.mark.parametrize("short_output", [False, True])  # type: ignore[misc]
def test_capture_requires_full_prompt(monkeypatch: pytest.MonkeyPatch, short_output: bool) -> None:
    manager = _manager(monkeypatch)
    runner = manager.runner
    last = object()
    runner.model.model = SimpleNamespace(layers=[last])
    layer = manager.layers[0]
    length = manager.prompt_len

    def record(_manager: object, entry: PrefillGraph, meta: AscendAttentionMetadata) -> None:
        assert runner.model.model.layers[-1] is last
        assert meta.seq_lens == (length,)
        assert entry.ids.numel() == entry.positions.numel() == length
        _record(manager, entry, meta)
        if short_output:
            entry.output = entry.output[:-1]

    monkeypatch.setattr(AscendGraphManager, "_capture", record)
    if short_output:
        with pytest.raises(RuntimeError, match="Prefill graph output length"):
            manager._capture_prefill("TND", length, 1)
        assert not manager._states
        return
    manager._capture_prefill("TND", length, 1)
    assert manager._states[-1][0] is layer.state
    manager.prefill["TND", length, 0].graph.replay.assert_called_once_with()


def test_prefill_fia_and_paged_prompt_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.qwen35.attention import full_attention

    length = 256
    q = torch.randn(length, 2, 4)
    k, v = torch.randn(2, length, 1, 4)
    slots = torch.arange(length - 1, -1, -1)
    meta = SimpleNamespace(
        seq_lens=(length,),
        slot_mapping=slots,
        block_table=torch.arange(2),
        causal_mask=torch.zeros(1, dtype=torch.bool),
    )
    cache = torch.zeros(2, 2, 128, 1, 4)
    fia = Mock(return_value=(q, None))
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score_v2=fia)
    )
    layer = SimpleNamespace(layer_name="last")
    with pytest.raises(ValueError, match="complete query sequence"):
        full_attention(layer, q[-128:], k, v, cache, meta, 0.5)
    fia.assert_not_called()
    assert not cache.count_nonzero()
    actual = full_attention(layer, q, k, v, cache, meta, 0.5)
    fia.assert_called_once()
    kwargs = fia.call_args.kwargs
    assert kwargs["actual_seq_qlen"] == kwargs["actual_seq_kvlen"] == [length]
    assert kwargs["sparse_mode"] == 3 and kwargs["input_layout"] == "TND"
    torch.testing.assert_close(actual, q)
    torch.testing.assert_close(cache.flatten(1, 2)[:, slots], torch.stack([k, v]))


def _layer(*, incremental: bool = True, direct: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        state=None,
        parents=None,
        delta_step=None,
        prefill_z=object() if incremental else None,
        direct_prefill=direct,
        key_dim=2048,
        value_dim=2048,
        native_conv_calls=0,
        conv_scratch_calls=0,
        direct_conv_calls=0,
        delta_calls=0,
        terminal_conv_scratch=None,
        conv_prompt=None,
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    "width,variant",
    [
        (1, "width"),
        (64, "width"),
        (4, "supported"),
        (20, "supported"),
        (128, "supported"),
        (128, "full_state"),
        (128, "indirect"),
    ],
)
def test_compact_conv_plan(monkeypatch: pytest.MonkeyPatch, width: int, variant: str) -> None:
    layers = (_layer(), _layer())
    layers[1].direct_prefill = variant != "indirect"
    manager = _manager(
        monkeypatch, width=width, incremental=variant != "full_state", gdn_layers=layers
    )
    plan = manager.startup_plan_factors()
    assert plan["compact_conv"] is (variant == "supported")
    assert plan["terminal_conv_scratch"] is (variant not in ("supported", "full_state"))
    if variant in ("supported", "width"):
        layers[1].value_dim = 4096
        other = _manager(monkeypatch, width=width, incremental=True, gdn_layers=layers)
        assert not other.compact_conv and other.startup_plan_factors()["terminal_conv_scratch"]


def _compact_capture(monkeypatch: pytest.MonkeyPatch, fault: str = "") -> Qwen35Graphs:
    """Use real startup and teardown, replacing only the device graph recording."""
    layers = (_layer(), _layer())
    manager = _manager(monkeypatch, (128,), width=128, incremental=True, gdn_layers=layers)
    runner = manager.runner

    def record(
        _manager: object,
        entry: PrefillGraph | DecodeGraph,
        meta: AscendAttentionMetadata | BeamDecodeMetadata,
    ) -> None:
        nonlocal fault
        entry.graph = Mock()
        entry.output = torch.empty(entry.ids.numel(), 1)
        meta.native_fia_calls = 1
        for i, layer in enumerate(layers):
            if not isinstance(meta, BeamDecodeMetadata):
                layer.native_conv_calls += 1
                assert layer.terminal_conv_scratch is layer.conv_prompt is None
                layer.state = (torch.empty(1, 3, 6144, dtype=torch.bfloat16), object())
                continue
            step = meta.decode_step
            assert layer.delta_step == step and layer.parents is manager._parents[step]
            assert layer.state is manager._states[step - 1][i]
            assert layer.conv_prompt is manager._states[-1][i][0]
            assert layer.terminal_conv_scratch is manager._terminal_conv_scratch is None
            layer.delta_calls += 1
            if fault != "missing direct" and not (fault == "partial D2" and step == 1 and i == 1):
                layer.direct_conv_calls += 1
            if step == 0:
                # A contiguous slice can still pin a larger backing allocation.
                rows = 129 if fault == "oversized" else 128
                token = torch.empty(rows, 6144, dtype=torch.bfloat16)[:128]
                layer.state = (token, object())
                layer.raw_record = weakref.ref(token)
            else:
                assert layer.state[0] is layer.raw_record()
                if fault == "interrupt" and i == 1:
                    fault = ""
                    runner.synchronize.side_effect = RuntimeError("fence failed")
                    raise RuntimeError("interrupted D2")
                if fault != "terminal state":
                    layer.state = None

    monkeypatch.setattr(AscendGraphManager, "_capture", record)
    return manager


def test_compact_conv_replay_and_session_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _compact_capture(monkeypatch)
    assert manager.capture_startup()
    rows = manager._parent_rows
    assert rows is not None and torch.equal(rows, torch.arange(128))
    assert manager._terminal_conv_scratch is None
    assert manager._states[1] == (None, None)
    stats = manager.status()["capture_stats"]
    assert stats["prefill"]["conv_scratch_calls"] == 0
    assert stats["prefill"]["native_conv_calls"] == 2
    assert stats["prefill"]["direct_conv_calls"] == 0
    assert stats["decode0"]["conv_record_bytes"] == 2 * 128 * 6144 * 2
    for stage in ("decode0", "decode1"):
        counts = stats[stage]
        assert counts.get("conv_scratch_bytes", 0) == 0
        assert counts["native_conv_calls"] == counts["conv_scratch_calls"] == 0
        assert counts["direct_conv_calls"] == counts["delta_calls"] == counts["gdn_layers"] == 2

    ids = torch.arange(128)
    prefill = AscendAttentionMetadata((0, 128), (128,), torch.zeros(1, 1, dtype=torch.int32), ids)
    for parents in (ids.flip(0), (ids % 2) * 127):
        manager.replay(ids, ids, prefill)
        for step, valid in enumerate((torch.zeros_like(ids), parents)):
            entry = manager.decode[1, 128, step]
            calls = entry.graph.replay.call_count
            for bad in (-1, 1 if step == 0 else 128):
                manager.layers[0].parents = valid.clone()
                manager.layers[0].parents[-1] = bad
                with pytest.raises((IndexError, RuntimeError)):
                    manager.replay(ids, ids, entry.metadata)
                assert manager.expect == step and entry.graph.replay.call_count == calls
            for layer in manager.layers:
                layer.parents = valid
            manager.replay(ids, ids, entry.metadata)
            assert torch.equal(manager._parents[step], valid)
            for i, layer in enumerate(manager.layers):
                assert layer.state is manager._states[step][i]
                assert layer.parents is layer.terminal_conv_scratch is layer.conv_prompt is None
        manager.reset_session()
        assert manager._parent_rows is rows and manager._terminal_conv_scratch is None
        assert all(layer.raw_record() is not None for layer in manager.layers)
    assert manager.per_step == [2, 2]
    manager.close()
    assert manager._terminal_conv_scratch is manager._parent_rows is None
    assert all(layer.raw_record() is None for layer in manager.layers)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("fault", "match"),
    [
        ("missing direct", "direct convolution"),
        ("partial D2", "direct convolution"),
        ("oversized", "convolution record"),
        ("terminal state", "terminal"),
    ],
)
def test_compact_conv_rejects_invalid_capture(
    monkeypatch: pytest.MonkeyPatch, fault: str, match: str
) -> None:
    manager = _compact_capture(monkeypatch, fault)
    with pytest.raises(RuntimeError, match=match):
        manager.capture_startup()
    assert not manager.captured and not manager._states and not manager._capture_stats
    assert manager._terminal_conv_scratch is manager._parent_rows is None


def test_compact_conv_failed_fence_keeps_storage_until_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _compact_capture(monkeypatch, "interrupt")
    with pytest.raises(RuntimeError, match="interrupted D2") as error:
        manager.capture_startup()
    assert "fence failed" in str(error.value.__notes__)
    assert not manager.captured and not manager.status()["capture_stats"]
    rows = manager._parent_rows
    assert rows is not None and manager._terminal_conv_scratch is None
    assert 0 in manager._states and 1 not in manager._states
    for layer in manager.layers:
        assert layer.raw_record() is not None
        assert layer.delta_step is layer.terminal_conv_scratch is layer.conv_prompt is None
    manager.runner.synchronize.side_effect = None
    assert manager.capture_startup()
    assert manager._terminal_conv_scratch is None
    assert manager._parent_rows is not None and manager._parent_rows is not rows
    manager.close()
    assert manager._terminal_conv_scratch is manager._parent_rows is None
