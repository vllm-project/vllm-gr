#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Convert an MLCommons HSTU dense checkpoint to a vLLM model directory.

The MLCommons checkpoint keeps ``dense_dict`` under the module names of the
original torchrec implementation (``_hstu_transducer._stu_module._stu_layers``,
``_item_embedding_mlp``, ...).  This converter rewrites every tensor to the
parameter name that ``vllm_gr.models.model.hstu.HSTUForCausalLM`` exposes, so
the resulting ``model.safetensors`` can be loaded by the model directly, with
no name translation table on the loading side.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

_TRANSDUCER_ROOT = "_hstu_transducer."
_STU_LAYERS_ROOT = "_stu_module._stu_layers."
_DENSE_HEADS = ("_item_embedding_mlp.", "_multitask_module.")
_EMBEDDING_TABLES = ("item", "user", "category")

# torchrec spells the STU sub-modules `_uvqk` / `_output` / `_..._norm` and
# stores linear weights transposed ([in, out]); vLLM-GR spells them
# `_linear_uvqk` / `_linear_proj` / `_..._layernorm` and stores weights as
# [out, in].
_STU_MODULES = {
    "_input_norm": "_input_layernorm",
    "_output_norm": "_output_layernorm",
    "_uvqk": "_linear_uvqk",
    "_output": "_linear_proj",
}
# torchrec calls the uvqk bias `_beta`, vLLM-GR calls it `bias`.
_STU_SUFFIXES = {"beta": "bias"}
_EMBEDDING_DIM = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--item-vocab-size", type=int, default=4096)
    parser.add_argument("--user-vocab-size", type=int, default=1024)
    parser.add_argument("--category-vocab-size", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    return parser.parse_args()


def _convert_stu_layer(rest: str, tensor: torch.Tensor) -> tuple[str, torch.Tensor]:
    """``_stu_module._stu_layers.<i>._uvqk_weight`` -> ``model.layers.<i>._linear_uvqk.weight``."""
    layer, _, parameter = rest.removeprefix(_STU_LAYERS_ROOT).partition(".")
    stem, _, suffix = parameter.rpartition("_")
    module = _STU_MODULES.get(stem)
    if module is None:
        raise ValueError(f"unknown STU parameter {parameter!r}")
    if tensor.dim() == 2:
        # torchrec keeps linear weights as [in, out].
        tensor = tensor.T
    return f"model.layers.{layer}.{module}.{_STU_SUFFIXES.get(suffix, suffix)}", tensor


def _convert_entry(name: str, tensor: torch.Tensor) -> tuple[str, torch.Tensor]:
    """Rewrite one checkpoint tensor name to its vLLM-GR parameter name."""
    if name.startswith(_TRANSDUCER_ROOT):
        rest = name.removeprefix(_TRANSDUCER_ROOT)
        if rest.startswith(_STU_LAYERS_ROOT):
            return _convert_stu_layer(rest, tensor)
        if rest.startswith("_input_preprocessor._batched_contextual_linear_"):
            # torchrec keeps a leading batch dim on the batched linear and
            # stores its weight as [in, out]; the MLCommons preprocessor
            # computes x @ W + b while ReplicatedLinear applies x @ weight.T + b.
            # The weight is therefore transposed after the leading batch dim
            # is dropped; the bias is only squeezed.
            target = "model._input_preprocessor._batched_contextual_linear"
            if rest.endswith("_weights"):
                return f"{target}.weight", tensor.squeeze(0).T
            return f"{target}.bias", tensor.squeeze(0)
        # `_input_preprocessor`, `_positional_encoder` and `_output_postprocessor`
        # keep their names; only the transducer root moves under `model.`.
        return f"model.{rest}", tensor

    for table in _EMBEDDING_TABLES:
        prefix = f"_{table}_embedding."
        if name.startswith(prefix):
            rest = name.removeprefix(prefix)
            return f"_embedding_collection._{table}_embedding.{rest}", tensor

    for head in _DENSE_HEADS:
        if name.startswith(head):
            return f"_dense_module.{name}", tensor

    raise ValueError(f"unrecognised checkpoint tensor {name!r}")


def convert_dense_dict(dense: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    for name, tensor in dense.items():
        target, converted = _convert_entry(name, tensor.detach())
        if target in weights:
            raise ValueError(f"checkpoint maps two tensors onto {target!r}")
        weights[target] = converted.contiguous().clone()
    return weights


def main() -> None:
    args = parse_args()
    action_weights = [1, 2, 4, 8, 16]
    action_vocab_size = 1 << len(action_weights)
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    dense = checkpoint.get("dense_dict")
    if not isinstance(dense, dict):
        raise ValueError("checkpoint does not contain dense_dict")
    if len(dense) != 86:
        raise ValueError(f"expected 86 dense tensors, got {len(dense)}")

    weights = convert_dense_dict(dense)
    embedding_configs = []
    generator = torch.Generator().manual_seed(0)
    for table_name, vocab_size in (
        ("item", args.item_vocab_size),
        ("user", args.user_vocab_size),
        ("category", args.category_vocab_size),
    ):
        embedding_config = {
            "table_name": table_name,
            "vocab_size": vocab_size,
            "dim": _EMBEDDING_DIM,
        }
        embedding_configs.append(embedding_config)
        name = f"_embedding_collection._{table_name}_embedding.weight"
        shape = (vocab_size, _EMBEDDING_DIM)
        weights[name] = torch.empty(shape).normal_(
            mean=0.0,
            std=0.02,
            generator=generator,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_file(weights, args.output_dir / "model.safetensors")

    config = {
        "architectures": ["HSTUForCausalLM"],
        "model_type": "hstu",
        "use_random_model": False,
        "max_seq_len": args.max_seq_len,
        "hidden_size": 512,
        "num_hidden_layers": 5,
        "num_attention_heads": 4,
        "head_dim": 128,
        "num_position_buckets": 8192,
        "num_time_buckets": 2048,
        "contextual_seq_len": 1,
        "preprocessor_hidden_dim": 256,
        "action_embedding_dim": 8,
        "action_weights": action_weights,
        "layernorm_epsilon": 1e-6,
        "vocab_size": args.item_vocab_size + action_vocab_size,
        "torch_dtype": "bfloat16",
        "task_config": {
            "embedding_configs": embedding_configs,
        },
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"converted {len(weights)} tensors")
    print(f"wrote {args.output_dir / 'model.safetensors'}")
    print(f"wrote {args.output_dir / 'config.json'}")


if __name__ == "__main__":
    main()
