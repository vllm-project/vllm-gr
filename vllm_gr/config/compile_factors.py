# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compile-factor view of vLLM ``additional_config`` for GR settings."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vllm_gr.config.parser import GR_CONFIG_KEY, compile_safe_gr_config_mapping


class GRAdditionalConfig(dict[str, Any]):
    """``additional_config`` that omits runtime-only GR fields from compile keys."""

    def compile_factors(self) -> dict[str, Any]:
        gr_mapping = self.get(GR_CONFIG_KEY)
        if not isinstance(gr_mapping, Mapping):
            return dict(self)
        safe_gr_mapping = compile_safe_gr_config_mapping(gr_mapping)
        if safe_gr_mapping is gr_mapping:
            return dict(self)
        return {**self, GR_CONFIG_KEY: safe_gr_mapping}
