# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""OneLA storage geometry and batch views without a device or model weights."""

import pytest
import torch

from vllm_gr.models.beam_model_spec import (
    BeamModelSpec,
    FullAttentionLayerSpec,
    GDNLayerSpec,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_SPEC = BeamModelSpec(
    "Qwen3_5ForCausalLM",
    "qwen3_5_text",
    False,
    (FullAttentionLayerSpec(0, 4, 2, 8), GDNLayerSpec(1, 2, 4, 8, 16, 4)),
)
_CPU = torch.device("cpu")


@pytest.mark.parametrize(  # type: ignore[misc]
    "batch,tokens", [(1, 2), (1, 3), (2, 5), (2, 8), (4, 5), (4, 8)]
)
def test_compact_workspace_prefix(batch: int, tokens: int) -> None:
    from vllm_gr.v1.worker.cuda.onela_backend import OneLAWorkspace

    storage = OneLAWorkspace(_SPEC, 3, 8, _CPU, batch_sizes=(1, 2, 4))
    assert storage.history.keys() == {1}
    assert storage.history[1].delta.shape == (6, 4, 3, 4, 16)
    view = storage.view(batch, 3, tokens)
    assert storage.view(batch, 3, 2) is view
    assert storage.view(batch, 3, tokens) is view
    written, paths, records = view
    slots = storage.max_tokens - 2
    assert written.shape == (slots * batch, 3)
    assert paths.shape == (batch, 3, slots)
    for field in records[1]:
        assert field.shape[:3] == (slots, batch, 3)
    # A two-axis slice leaves gaps between steps for a partial batch.
    for pool, live in zip(
        (storage.written, storage.paths, *storage.history[1]),
        (written, paths, *records[1]),
        strict=True,
    ):
        assert live.is_contiguous()
        assert pool.untyped_storage().data_ptr() == live.untyped_storage().data_ptr()
        pool.zero_()
        live.fill_(1)
        assert pool.view(-1)[: live.numel()].eq(1).all()
        assert pool.view(-1)[live.numel() :].eq(0).all()


def test_workspace_rejects_overcommit_and_incompatible_binding() -> None:
    from vllm_gr.v1.worker.cuda.onela_backend import OneLAWorkspace

    storage = OneLAWorkspace(_SPEC, 3, 8, _CPU, batch_sizes=(1, 2, 4))
    for batch, width, tokens in ((3, 3, 2), (5, 3, 2), (2, 2, 5), (1, 3, 9), (1, 3, 1)):
        with pytest.raises(ValueError, match="OneLA request"):
            storage.view(batch, width, tokens)

    def validate() -> None:
        storage.validate(_SPEC, max_batch=4, width=3, max_tokens=8, device=_CPU)

    validate()
    storage.progress.resize_(1)
    with pytest.raises(ValueError, match="workspace tensor"):
        validate()
    storage.progress.resize_(2)
    history = storage.history[1]
    for key in (
        history.key.half(),
        history.key.to("meta"),
        history.key[:, :, :2],
        history.key.transpose(1, 3).contiguous().transpose(1, 3),
    ):
        storage.history[1] = history._replace(key=key)
        with pytest.raises(ValueError, match="OneLA"):
            validate()
    storage.history = {0: history}
    with pytest.raises(ValueError, match="OneLA"):
        validate()


def test_decode_uses_the_convolution_weight_bound_during_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_gr.v1.worker.cuda import onela_backend

    storage = onela_backend.OneLAWorkspace(_SPEC, 3, 3, _CPU, batch_sizes=(1,))
    layer = SimpleNamespace(
        kv_cache=(torch.empty(2, 3, 96), torch.empty(2, 4, 16, 8)),
        conv1d=SimpleNamespace(weight=torch.empty(96, 1, 4), bias=None),
        A_log=torch.empty(4),
        dt_bias=torch.empty(4),
    )
    slots = storage.prompt_slots.fill_(1)
    proxy = onela_backend.OneLALayer(layer, slots, storage.history[1], storage.progress)
    # The offloader may substitute device weights only inside forward().
    layer.conv1d.weight = torch.zeros_like(layer.conv1d.weight)
    monkeypatch.setattr(torch.accelerator, "device_index", nullcontext)
    conv = Mock()
    monkeypatch.setattr(onela_backend, "_onela_conv1d_bound", conv)
    gdn = Mock()
    monkeypatch.setattr(onela_backend, "_onela_gdn_decode_bound", gdn)
    proxy.pending = (torch.ones(1, 3, dtype=torch.bool), storage.paths.view(1, 3, 1))
    x = torch.empty(3, 96)
    proxy._forward_core(x, x, x, x)
    assert conv.call_args.kwargs["prompt_slots"] is gdn.call_args.kwargs["prompt_slots"] is slots
    assert conv.call_args.args[1].data_ptr() == layer.conv1d.weight.data_ptr()
    assert conv.call_args.args[4] is proxy.records.raw
    assert conv.call_args.kwargs["progress"] is gdn.call_args.kwargs["progress"] is storage.progress
    assert conv.call_args.kwargs["append_raw"] is True
    assert gdn.call_args.kwargs["copy_raw"] is False
    with pytest.raises(RuntimeError, match="no pending"):
        proxy._forward_core(x, x, x, x)


@pytest.mark.parametrize("capacity,size", [(1, 1), (4, 1), (4, 2), (4, 3)])  # type: ignore[misc]
def test_prefill_binds_each_gdn_group_in_logical_batch_order(
    capacity: int, size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.utils import torch_utils

    from vllm_gr.v1.worker.cuda.onela_backend import OneLABatch, OneLAWorkspace

    spec = BeamModelSpec(
        "Qwen3_5ForCausalLM",
        "qwen3_5_text",
        False,
        (*_SPEC.layers, GDNLayerSpec(2, 2, 4, 8, 16, 4), GDNLayerSpec(3, 2, 4, 8, 16, 4)),
    )
    storage = OneLAWorkspace(spec, 3, 8, _CPU, batch_sizes=tuple(range(1, capacity + 1)))
    upload = Mock(wraps=torch_utils.async_tensor_h2d)
    monkeypatch.setattr(torch_utils, "async_tensor_h2d", upload)
    entries = [
        SimpleNamespace(layer_idx=i, layer_name=str(i), kv_cache_group_id=g)
        for i, g in enumerate((1, 2, 0, 2))
    ]
    native = {
        name: SimpleNamespace(kv_cache=(torch.empty(10, 3, 96), torch.empty(10, 4, 16, 8)))
        for name in ("1", "2", "3")
    }
    worker = SimpleNamespace(
        model_config=SimpleNamespace(mrope_num_dims=3),
        compilation_config=SimpleNamespace(static_forward_context=native),
        kv_cache_config=SimpleNamespace(num_blocks=10),
        _gr_onela_workspace=storage,
        _gr_beam_kv_cache_mapping=SimpleNamespace(
            groups=[SimpleNamespace(block_size=32)] * 3,
            full_attention_group_id=1,
            layers=entries,
        ),
    )
    a = SimpleNamespace(
        req_id="a", prompt_len=17, num_computed_tokens=0, block_ids=([5], [3, 4], [2])
    )
    b = SimpleNamespace(req_id="b", prompt_len=1, num_computed_tokens=0, block_ids=([1], [6], [9]))
    c = SimpleNamespace(req_id="c", prompt_len=2, num_computed_tokens=0, block_ids=([3], [7], [6]))
    requests = [a, b, c][:size]
    output = SimpleNamespace(
        scheduled_new_reqs=requests[1:] + requests[:1],
        num_scheduled_tokens={r.req_id: r.prompt_len for r in requests},
    )
    stage = SimpleNamespace(
        request_ids=tuple(r.req_id for r in requests),
        beam_params=SimpleNamespace(beam_width=3, max_tokens=3),
        user_kv_cached_tokens=None,
        prefix_cached_tokens=0,
    )
    # Startup and a live step bind the same capacity-strided path prefix.
    active = torch.zeros(size, 2, dtype=torch.bool)
    for bad_mask in (active[:, :0], active.new_empty(size, 4)):
        with pytest.raises(ValueError, match="OneLA capture width"):
            OneLABatch.for_capture(worker, bad_mask)
    capture = OneLABatch.for_capture(worker, active)
    assert not storage.progress.any()
    assert not storage.prompt_slots[: 2 * size].any()
    captured = capture.bind_layers()["1"].pending
    assert captured is not None and captured[0] is active
    capture.finish()

    batch = OneLABatch.from_prefill(worker, output, stage)
    upload.assert_called_once()
    table = upload.call_args.kwargs["out"]
    assert table.shape == (2, size) and table.is_contiguous()
    assert table.data_ptr() == storage.prompt_slots.data_ptr()
    assert batch.paths.shape == (size, 3, storage.max_tokens - 2)
    assert "layers" not in vars(batch)
    first, second = batch.layers["1"].prompt_slots, batch.layers["2"].prompt_slots
    assert first.tolist() == [2, 9, 6][:size]
    assert second.tolist() == [5, 1, 3][:size]
    assert first is batch.layers["3"].prompt_slots
    assert first.data_ptr() == table[1].data_ptr()
    assert second.data_ptr() == table[0].data_ptr()
    for name, layer in batch.layers.items():
        conv, ssm = native[name].kv_cache
        assert layer.state.data_ptr() == ssm.data_ptr()
        assert layer.conv.data_ptr() == conv.data_ptr()

    resolve = Mock()
    monkeypatch.setattr("vllm_gr.v1.worker.cuda.onela_backend.resolve_onela_parents", resolve)
    state = SimpleNamespace(
        history_parent_ids=torch.empty(size, 3, 3, dtype=torch.int32),
        error_code=torch.zeros(size, dtype=torch.int32),
    )
    batch.prepare(state, active, 0)
    assert resolve.call_args.args[3] is batch.paths
    pending = batch.bind_layers()["1"].pending
    assert pending is not None and pending[0] is active
    for paths in (captured[1], pending[1]):
        assert paths.shape == (size, 2, storage.max_tokens - 2)
        assert paths.stride() == batch.paths.stride()
        assert paths.data_ptr() == batch.paths.data_ptr()

    for bad in ([0], [10], [], [8, 9]):
        a.block_ids = ([5], [3, 4], bad)
        with pytest.raises(ValueError, match="GDN"):
            OneLABatch.from_prefill(worker, output, stage)
    a.block_ids = ([5], [3, 4], [2])
    if size > 1:
        b.block_ids = ([1], [6], [2])
        with pytest.raises(ValueError, match="distinct"):
            OneLABatch.from_prefill(worker, output, stage)
        b.block_ids = ([1], [6], [9])
    output.num_scheduled_tokens["a"] = 0
    with pytest.raises(ValueError, match="complete prompt"):
        OneLABatch.from_prefill(worker, output, stage)
    for scheduled in (requests[1:], [a, a], [a, b, a]):
        output.scheduled_new_reqs = scheduled
        with pytest.raises(ValueError, match="native Prefill"):
            OneLABatch.from_prefill(worker, output, stage)


@pytest.mark.parametrize(  # type: ignore[misc]
    "computed, announced, scheduled, valid",
    [(4, 4, 3, True), (0, 0, 7, True), (4, 0, 3, False), (0, 4, 7, False), (4, 4, 7, False)],
)
@pytest.mark.parametrize("field", ["user_kv_cached_tokens", "prefix_cached_tokens"])  # type: ignore[misc]
def test_prefill_accepts_only_the_announced_hit(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    computed: int,
    announced: int,
    scheduled: int,
    valid: bool,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from vllm_gr.v1.worker.cuda.onela_backend import OneLABatch

    monkeypatch.setattr(OneLABatch, "__init__", lambda self, *args: None)
    worker = SimpleNamespace(_gr_beam_kv_cache_mapping=SimpleNamespace(groups=(0, 1, 2)))
    request = SimpleNamespace(
        req_id="r", prompt_len=7, num_computed_tokens=computed, block_ids=([1], [2], [3])
    )
    output = SimpleNamespace(scheduled_new_reqs=[request], num_scheduled_tokens={"r": scheduled})
    stage = SimpleNamespace(
        request_ids=("r",),
        beam_params=SimpleNamespace(beam_width=3, max_tokens=3),
        **{"user_kv_cached_tokens": None, "prefix_cached_tokens": 0, field: announced},
    )
    with nullcontext() if valid else pytest.raises(ValueError, match="complete prompt"):
        OneLABatch.from_prefill(worker, output, stage)
