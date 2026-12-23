# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3 checkpoint projections and their fused runtime counterparts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..mxfp import GROUP_SIZE, MXFormat, can_fuse

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import VllmConfig

PROJECTIONS = {
    "self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "self_attn.o_proj": ("self_attn.o_proj",),
    "mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
    "mlp.down_proj": ("mlp.down_proj",),
}


def validate_checkpoint(config: VllmConfig, fmt: MXFormat) -> None:
    layers = getattr(config.model_config.hf_config, "num_hidden_layers", None)
    if type(layers) is not int or layers <= 0:
        raise ValueError("MXFP Beam requires a positive num_hidden_layers")
    desc = config.quant_config.quant_description
    scheme = fmt.scheme
    for name in ("lm_head.weight", "model.embed_tokens.weight"):
        if desc.get(name) != "FLOAT":
            raise ValueError(f"MXFP Beam requires unquantized {name}")
    expected = {
        f"model.layers.{i}.{part}.weight"
        for i in range(layers)
        for parts in PROJECTIONS.values()
        for part in parts
    }
    for name in sorted(expected):
        if desc.get(name) != scheme:
            raise ValueError(
                f"MXFP Beam requested {fmt.value} ({scheme}), but {name} has {desc.get(name)!r}"
            )
    for name, value in desc.items():
        if name == "group_size" or name in expected:
            continue
        if not isinstance(name, str) or not name.endswith((".weight", ".bias")) or value != "FLOAT":
            raise ValueError(f"Unsupported MXFP Beam descriptor entry: {name}")


def validate_loaded_model(model: Module, config: VllmConfig, fmt: MXFormat) -> None:
    expected_linear = fmt.linear_type()
    modules = dict(model.named_modules())
    for i in range(config.model_config.hf_config.num_hidden_layers):
        for projection in PROJECTIONS:
            name = f"model.layers.{i}.{projection}"
            method = getattr(modules.get(name), "quant_method", None)
            linear = getattr(method, "quant_method", None)
            if (
                not isinstance(linear, expected_linear)
                or getattr(linear, "group_size", None) != GROUP_SIZE
            ):
                raise ValueError(f"Expected native Ascend {fmt.scheme} Linear at {name}")


def apply_fusions(model: Module, fmt: MXFormat) -> None:
    """Bind only graph-local producers with matching native MX consumers."""
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer

    from ..fusions import MXRMSNorm, MXSwiGLU

    for layer in model.modules():
        if not isinstance(layer, Qwen3DecoderLayer):
            continue
        mlp = layer.mlp
        for name, linear in (
            ("input_layernorm", layer.self_attn.qkv_proj),
            ("post_attention_layernorm", mlp.gate_up_proj),
        ):
            norm = getattr(layer, name)
            if (
                isinstance(norm, RMSNorm)
                and getattr(norm, "bias", None) is None
                and can_fuse(linear, fmt)
            ):
                setattr(layer, name, MXRMSNorm(norm, fmt=fmt).train(norm.training))
        down = mlp.down_proj
        if isinstance(mlp.act_fn, SiluAndMul) and can_fuse(down, fmt):
            mlp.act_fn = MXSwiGLU(fmt=fmt).train(mlp.act_fn.training)
