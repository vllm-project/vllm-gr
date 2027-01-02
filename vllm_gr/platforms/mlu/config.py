# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Options owned by the Cambricon GR backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_gr.config import GRConfig


@dataclass(frozen=True)
class MLUOptions:
    paged_decode: bool = False

    @classmethod
    def from_gr_config(cls, gr: GRConfig) -> MLUOptions:
        options = gr.backend_options.get("mlu", {})
        unknown = options.keys() - {"paged_decode"}
        if unknown:
            raise ValueError(f"Unknown gr.backend_options.mlu settings: {sorted(unknown)}")
        paged_decode = options.get("paged_decode", False)
        if type(paged_decode) is not bool:
            raise ValueError("gr.backend_options.mlu.paged_decode requires a boolean")
        return cls(paged_decode=paged_decode)
