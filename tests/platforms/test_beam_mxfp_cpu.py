# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host checks for Ascend MXFP Beam admission."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.helpers.ascend_platform import AscendGRPlatform
from tests.helpers.gr_config import engine_args_from_file
from vllm_gr.config.execution import validate_gr_execution_runtime
from vllm_gr.engine import arg_utils
from vllm_gr.platforms.interface import UnspecifiedGRPlatform

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _config(scheme: str = "W8A8_MXFP8") -> Any:
    projections = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.up_proj",
        "mlp.gate_proj",
        "mlp.down_proj",
    )
    desc = {
        "group_size": 32,
        "lm_head.weight": "FLOAT",
        "model.embed_tokens.weight": "FLOAT",
        "model.norm.weight": "FLOAT",
        **{f"model.layers.{i}.{key}.weight": scheme for i in range(2) for key in projections},
    }
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"], num_hidden_layers=2),
            quantization="ascend",
            dtype=torch.bfloat16,
        ),
        additional_config={
            "vllm_gr_beam_quantization": "mxfp4" if scheme == "W4A4_MXFP4" else "mxfp8"
        },
        quant_config=SimpleNamespace(quant_description=desc),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        scheduler_config=SimpleNamespace(async_scheduling=True),
    )


@pytest.mark.parametrize("scheme", ["W4A4_MXFP4", "W8A8_MXFP8"])  # type: ignore[misc]
def test_quantized_beam_dispatch(monkeypatch: pytest.MonkeyPatch, scheme: str) -> None:
    cfg = _config(scheme)
    monkeypatch.setattr(
        "vllm_gr.platforms.get_current_gr_platform", lambda **kw: AscendGRPlatform()
    )
    validate_gr_execution_runtime(cfg)
    cfg.parallel_config = SimpleNamespace(tensor_parallel_size=2)
    with pytest.raises(ValueError, match="TP/PP"):
        validate_gr_execution_runtime(cfg)


def test_default_platform_rejects_quantization(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _config()
    monkeypatch.setattr(
        "vllm_gr.platforms.get_current_gr_platform", lambda **kw: UnspecifiedGRPlatform()
    )
    with pytest.raises(ValueError, match="does not support quantization"):
        validate_gr_execution_runtime(cfg)
    cfg.model_config.quantization = None
    validate_gr_execution_runtime(cfg)


@pytest.mark.parametrize(  # type: ignore[misc]
    "name,value",
    [
        ("group_size", 64),
        ("model.layers.1.mlp.up_proj.weight", "W4A4_MXFP4"),
        ("model.layers.0.self_attn.q_proj.weight", "W4A8_MXFP"),
        ("lm_head.weight", "W8A8_MXFP8"),
        ("model.embed_tokens.weight", "W8A8_MXFP8"),
        ("model.layers.1.self_attn.v_proj.weight", "FLOAT"),
        ("model.layers.0.mlp.up_proj.weight", "W8A8"),
        ("model.norm.weight", "W8A8_MXFP8"),
        ("model.layers.0.self_attn.k_proj.bias", "W8A8_MXFP8"),
        ("kv_cache_type", "C8"),
    ],
)
def test_incompatible_descriptor(name: str, value: object) -> None:
    cfg = _config()
    cfg.quant_config.quant_description[name] = value
    with pytest.raises(ValueError, match="MXFP"):
        AscendGRPlatform().validate_beam_quantization(cfg)


def test_missing_projection() -> None:
    cfg = _config()
    del cfg.quant_config.quant_description["model.layers.1.self_attn.q_proj.weight"]
    with pytest.raises(ValueError, match="q_proj"):
        AscendGRPlatform().validate_beam_quantization(cfg)


@pytest.mark.parametrize(  # type: ignore[misc]
    "section,field,value",
    [
        ("model_config", "quantization", "fp8"),
        ("model_config", "dtype", torch.float16),
        ("hf_config", "architectures", ["Qwen3MoeForCausalLM"]),
        ("hf_config", "num_hidden_layers", 0),
        ("cache_config", "cache_dtype", "fp8"),
        ("quant_config", "quant_description", None),
    ],
)
def test_incompatible_config(section: str, field: str, value: object) -> None:
    cfg = _config()
    obj = cfg.model_config.hf_config if section == "hf_config" else getattr(cfg, section)
    setattr(obj, field, value)
    with pytest.raises(ValueError):
        AscendGRPlatform().validate_beam_quantization(cfg)


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])  # type: ignore[misc]
def test_explicit_format(monkeypatch: pytest.MonkeyPatch, fmt: str, tmp_path: Path) -> None:
    platform = AscendGRPlatform()
    monkeypatch.setattr(arg_utils, "get_current_gr_platform", lambda: platform)
    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", lambda **kw: platform)
    monkeypatch.setattr(AscendGRPlatform, "check_and_update_gr_config", lambda *args: None)
    args = engine_args_from_file(tmp_path, {"gr": {}})
    args.quantization = fmt
    args.additional_config["other"] = 1

    def native_config(native: Any, *unused: Any) -> Any:
        assert native.quantization == "ascend"
        assert native.additional_config == {"other": 1}
        cfg = _config("W8A8_MXFP8" if fmt == "mxfp4" else "W4A4_MXFP4")
        cfg.additional_config = dict(native.additional_config)
        return cfg

    monkeypatch.setattr(arg_utils, "origin_create_engine_config", native_config)
    with pytest.raises(ValueError, match=f"requested {fmt}"):
        arg_utils.create_engine_config(args)
    assert args.quantization == fmt
    assert "vllm_gr_beam_quantization" not in args.additional_config


def test_no_format_inference() -> None:
    cfg = _config()
    cfg.additional_config = {}
    with pytest.raises(ValueError, match="explicit quantization"):
        AscendGRPlatform().validate_beam_quantization(cfg)
    with pytest.raises(ValueError, match="explicit quantization"):
        AscendGRPlatform().beam_quantization_backend("ascend")


def test_adapter_dispatch_rejects_ambiguous_architectures() -> None:
    from vllm_gr.platforms.ascend.quantization.models import qwen3
    from vllm_gr.platforms.ascend.quantization.registry import get_adapter

    cfg = _config()
    assert get_adapter(cfg) is qwen3
    for architectures in ([], ["Qwen3ForCausalLM", "Other"], ["Other"], None):
        cfg.model_config.hf_config.architectures = architectures
        with pytest.raises(ValueError, match="architecture"):
            get_adapter(cfg)


def test_worker_validates_all_bindings_before_fusion(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from unittest.mock import Mock

    from vllm_gr.platforms.ascend.quantization import prepare_quantized_model
    from vllm_gr.platforms.ascend.quantization.models import qwen3
    from vllm_gr.platforms.ascend.quantization.mxfp import MXFormat

    class Linear:
        group_size = 32

    monkeypatch.setitem(
        sys.modules, "vllm_ascend.device.device_config", SimpleNamespace(is_950=lambda: True)
    )
    monkeypatch.setattr(MXFormat, "linear_type", lambda self: Linear)
    fuse = Mock()
    monkeypatch.setattr(qwen3, "apply_fusions", fuse)
    cfg = _config()
    model = Mock()
    modules = {
        f"model.layers.{i}.{name}": SimpleNamespace(
            quant_method=SimpleNamespace(quant_method=Linear())
        )
        for i in range(2)
        for name in qwen3.PROJECTIONS
    }
    model.named_modules.return_value = modules.items()
    last = modules["model.layers.1.mlp.down_proj"].quant_method
    last.quant_method = object()
    with pytest.raises(ValueError, match="down_proj"):
        prepare_quantized_model(model, cfg)
    fuse.assert_not_called()
    last.quant_method = Linear()
    prepare_quantized_model(model, cfg)
    fuse.assert_called_once_with(model, MXFormat.MXFP8)
