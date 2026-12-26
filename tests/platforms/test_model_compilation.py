# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Configuration contracts for the ``gr.model_compilation`` opt-out switch.

``true`` (the default) preserves vLLM's compilation settings. On CUDA and ROCm,
``false`` disables automatic model compilation before vLLM derives defaults
such as custom op selection, IR wrapping, and graph mode.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _compile_settings(config: Any) -> tuple[Any, ...]:
    compilation = config.compilation_config
    return (
        compilation.mode,
        list(compilation.custom_ops),
        compilation.ir_enable_torch_wrap,
        compilation.cudagraph_mode,
    )


def _write_model(tmp_path: Path) -> str:
    from transformers import Qwen3Config

    path = tmp_path / "model"
    Qwen3Config(
        vocab_size=1024,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=512,
        max_position_embeddings=4096,
        architectures=["Qwen3ForCausalLM"],
    ).save_pretrained(path)
    return str(path)


def _engine_config(
    model: str, gr: dict[str, object], *, service: Any = None, **compilation: Any
) -> tuple[Any, Any]:
    from vllm.engine.arg_utils import EngineArgs
    from vllm.platforms import current_platform

    from tests.helpers.gr_config import test_platform
    from vllm_gr.engine import arg_utils

    args = EngineArgs(
        model=model,
        skip_tokenizer_init=True,
        load_format="dummy",
        async_scheduling=True,
        enable_chunked_prefill=False,
        additional_config={"vllm_gr": {"gr": gr}},
        compilation_config={"backend": "inductor", **compilation},
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=8,
    )
    with (
        patch.object(type(current_platform), "check_and_update_config", return_value=None),
        patch.object(type(current_platform), "support_static_graph_mode", return_value=True),
        patch.object(
            arg_utils,
            "get_current_gr_platform",
            return_value=service if service is not None else test_platform("cuda"),
        ),
    ):
        config = arg_utils.create_engine_config(args)
    return config, args


@pytest.mark.parametrize("explicit_compile", [False, True])  # type: ignore[misc]
def test_model_compilation_false_matches_native_mode_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_compile: bool
) -> None:
    from vllm.config import CompilationMode

    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    model = _write_model(tmp_path)
    options = {"mode": CompilationMode.VLLM_COMPILE} if explicit_compile else {}
    config, args = _engine_config(model, {"model_compilation": False}, **options)
    native, _ = _engine_config(model, {}, mode=CompilationMode.NONE)

    assert _compile_settings(config) == _compile_settings(native)
    assert config.compilation_config.mode is CompilationMode.NONE
    if explicit_compile:
        # The caller's EngineArgs compilation settings are left untouched.
        assert args.compilation_config.mode is CompilationMode.VLLM_COMPILE


def test_model_compilation_true_and_default_preserve_compilation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.config import CompilationMode

    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    model = _write_model(tmp_path)
    default, _ = _engine_config(model, {})
    enabled, _ = _engine_config(model, {"model_compilation": True})

    assert _compile_settings(default) == _compile_settings(enabled)
    assert default.compilation_config.mode is CompilationMode.VLLM_COMPILE


def test_vendor_cuda_subclass_honors_model_compilation_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.config import CompilationMode

    from tests.helpers.cuda_platform import CudaGRPlatform

    class VendorCudaPlatform(CudaGRPlatform):
        backend_id = "vendor_cuda"

    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    model = _write_model(tmp_path)
    vendor = VendorCudaPlatform()
    config, _ = _engine_config(model, {"model_compilation": False}, service=vendor)
    native, _ = _engine_config(model, {}, service=vendor, mode=CompilationMode.NONE)

    assert _compile_settings(config) == _compile_settings(native)
    assert config.compilation_config.mode is CompilationMode.NONE


def test_model_compilation_is_keyword_only() -> None:
    # The new switch must not shift GRConfig's positional fields: existing
    # callers such as GRConfig(None, False, 16, 2) in tests/config/test_schema.py
    # rely on beam_max_width / beam_max_decode_steps staying in their slots.
    from vllm_gr.config.models import GRConfig

    field = next(f for f in fields(GRConfig) if f.name == "model_compilation")
    assert field.kw_only
    config = GRConfig(None, False, 16, 2)
    assert config.beam_max_width == 16
    assert config.beam_max_decode_steps == 2
    assert config.model_compilation is True
