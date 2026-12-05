# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Keep GR transport keys outside the strict Cambricon config parser."""

from __future__ import annotations

from copy import copy
from functools import wraps
from typing import TYPE_CHECKING

from vllm_gr.config.parser import BACKEND_TRANSPORT_KEYS, GR_CONFIG_KEY

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_GR_CONFIG_KEYS = BACKEND_TRANSPORT_KEYS | {GR_CONFIG_KEY}
_PATCH_MARKER = "_vllm_gr_mlu_config_filter"


def apply_mlu_config_patch() -> int:
    """Filter GR keys at the vendor parser shared by frontend, Core and Worker."""
    from vllm_mlu.mlu_config import MluConfig

    original = MluConfig.from_vllm_config.__func__
    if getattr(original, _PATCH_MARKER, False):
        return 0

    @wraps(original)
    def parse_mlu_config(cls: type[MluConfig], vllm_config: VllmConfig) -> MluConfig:
        additional = vllm_config.additional_config
        if additional and not _GR_CONFIG_KEYS.isdisjoint(additional):
            parsed_config = copy(vllm_config)
            parsed_config.additional_config = {
                key: value for key, value in additional.items() if key not in _GR_CONFIG_KEYS
            }
            return original(cls, parsed_config)
        return original(cls, vllm_config)

    setattr(parse_mlu_config, _PATCH_MARKER, True)
    MluConfig.from_vllm_config = classmethod(parse_mlu_config)  # type: ignore[method-assign]
    return 1
