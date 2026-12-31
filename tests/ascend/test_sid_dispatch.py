# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Dispatch smoke tests with no device library installed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend_native.ops.xllm import _xattention_out, xattention

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_native_output_binding_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.npu.xattention_out import build
    from vllm_gr.platforms import compat

    versions = {
        "vllm": compat.SUPPORTED_VLLM_VERSION + "+empty",
        "torch": compat.SUPPORTED_NPU_TORCH_VERSION + "+cpu",
        "torch-npu": compat.SUPPORTED_TORCH_NPU_VERSION,
    }
    # A lookup of the external plugin would fail on the native CI image.
    monkeypatch.setattr(compat.metadata, "version", versions.__getitem__)
    receipt = build.runtime_versions()
    assert receipt == versions == _xattention_out._runtime_versions()
    versions["torch-npu"] = "0.0.0"
    assert receipt != _xattention_out._runtime_versions()
    with pytest.raises(RuntimeError, match="torch-npu"):
        build.runtime_versions()


def test_attention_no_duplicate_write_or_launch_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    events = []
    x = torch.empty(2, 2, 128)
    k = torch.empty(2, 1, 128)
    suffix = torch.empty(1, 2, 1, 2, 128)
    args = (
        x,
        k,
        k.clone(),
        torch.empty(2, 1, 1, 1, 128),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
        suffix,
        suffix.clone(),
        0,
        0.125,
    )
    out = torch.empty_like(x)

    def stock(*args: object) -> torch.Tensor:
        events.append("stock")
        return x

    def direct(*args: object) -> None:
        events.append("out")
        assert args[-1] is out

    ops = SimpleNamespace(x_attention=stock, cache_unshared_kv=lambda *a: events.append("cache"))
    monkeypatch.setattr(xattention, "_custom_ops", lambda: ops)
    monkeypatch.setattr(_xattention_out, "get_x_attention_out", lambda _: direct)
    assert xattention.xattention_decode(*args, out=out, appended=True) is out
    assert events == ["out"]
    # Output binding does not require a fused QKV producer.
    assert xattention.xattention_decode(*args, out=out) is out
    assert events == ["out", "cache", "out"]
    events.clear()
    assert xattention.xattention_decode(*args, out=x) is x
    assert events == ["cache", "stock"]

    monkeypatch.setattr(_xattention_out, "get_x_attention_out", lambda _: None)
    assert xattention.xattention_decode(*args, out=out, appended=True) is x
    assert events.pop() == "stock"

    def fail(*args: object) -> None:
        raise RuntimeError("after enqueue")

    monkeypatch.setattr(_xattention_out, "get_x_attention_out", lambda _: fail)
    with pytest.raises(RuntimeError, match="after enqueue"):
        xattention.xattention_decode(*args, out=out, appended=True)
    assert events == ["cache", "stock"]


def test_native_attention_uses_only_the_matching_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm")
    from dataclasses import replace

    from vllm_ascend_native.attention.backend import AscendAttentionImpl
    from vllm_ascend_native.attention.metadata import BeamDecodeMetadata
    from vllm_ascend_native.graph.sid_capture import DecodeBindings, bind_decode

    impl = AscendAttentionImpl(2, 128, 0.125, num_kv_heads=1)
    q = torch.zeros(2, 2, 128)
    k = torch.zeros(2, 1, 128)
    v = torch.zeros_like(k)
    cache = torch.zeros(2, 1, 1, 1, 128)
    suffix = torch.zeros(1, 2, 1, 2, 128)
    md = BeamDecodeMetadata(
        torch.zeros(1, 1, dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
        {"layer": (suffix, suffix.clone())},
        0,
        step_tensor=torch.ones(1, dtype=torch.int32),
        beam_slots=torch.zeros(1, dtype=torch.int32),
    )
    ops = SimpleNamespace(x_attention=lambda *args: q, cache_unshared_kv=lambda *args: None)
    monkeypatch.setattr(xattention, "_custom_ops", lambda: ops)
    monkeypatch.setattr(_xattention_out, "get_x_attention_out", lambda _: lambda *a: a[-1].fill_(1))
    output = torch.empty_like(q)
    bindings = DecodeBindings(md, {})
    layer = SimpleNamespace(layer_name="layer")
    with bind_decode(bindings):
        impl.forward(layer, q, k, v, cache, replace(md), output)
        assert not bindings.hits and torch.equal(output, q)
        bindings.record("layer", q, k, v)
        impl.forward(layer, q, k, v, cache, md, output)
        assert bindings.hits == {"qkv", "xattention_out"}
        assert torch.equal(output, torch.ones_like(q))
