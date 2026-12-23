# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MX formats and shared Ascend checks. Vendor imports stay on the worker."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import TYPE_CHECKING, Any

from vllm_gr.config.parser import BEAM_QUANTIZATION_KEY

if TYPE_CHECKING:
    from vllm.config import VllmConfig

GROUP_SIZE = 32


class MXFormat(str, Enum):
    MXFP4 = "mxfp4"
    MXFP8 = "mxfp8"

    @property
    def scheme(self) -> str:
        return {MXFormat.MXFP4: "W4A4_MXFP4", MXFormat.MXFP8: "W8A8_MXFP8"}[self]

    def linear_type(self) -> type:
        if self is MXFormat.MXFP4:
            from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import (
                AscendW4A4MXFP4DynamicLinearMethod,
            )

            return AscendW4A4MXFP4DynamicLinearMethod

        from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
            AscendW8A8MXFP8DynamicLinearMethod,
        )

        return AscendW8A8MXFP8DynamicLinearMethod


def parse_format(name: object) -> MXFormat:
    try:
        return MXFormat(name)
    except ValueError as exc:
        raise ValueError("MXFP Beam requires explicit quantization 'mxfp4' or 'mxfp8'") from exc


def validate_config(config: VllmConfig) -> MXFormat:
    model = config.model_config
    if model.quantization != "ascend":
        raise ValueError("MXFP Beam requires the Ascend ModelSlim loader")
    if str(model.dtype) != "torch.bfloat16" or config.cache_config.cache_dtype not in (
        "auto",
        "bfloat16",
    ):
        raise ValueError("MXFP Beam requires BF16 activations and BF16 KV cache")
    desc = getattr(getattr(config, "quant_config", None), "quant_description", None)
    if not isinstance(desc, Mapping) or desc.get("group_size") != GROUP_SIZE:
        raise ValueError("MXFP Beam requires a ModelSlim descriptor with group_size=32")
    return parse_format(
        (getattr(config, "additional_config", None) or {}).get(BEAM_QUANTIZATION_KEY)
    )


def can_fuse(linear: Any, fmt: MXFormat) -> bool:
    return (
        linear.tp_size == 1
        and linear.input_size_per_partition % GROUP_SIZE == 0
        and (
            fmt is MXFormat.MXFP4
            or linear.quant_method.quant_method.dynamic_mx_quant_scale_alg == 0
        )
    )
