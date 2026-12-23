# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Read attention selections using the platform's pinned vLLM KV API."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm_gr.config import GRConfig


def requested_ascend_decode_mode(gr: "GRConfig") -> str | None:
    mode = gr.npu_decode_execution
    return None if mode in (None, "auto") else mode


def collect_attention_by_kind(runner: Any) -> dict[str, list[str]]:
    groups = getattr(runner, "attn_groups", ())
    if not groups:
        return {}

    from vllm.v1.core.single_type_kv_cache_manager import get_kv_cache_kind

    cache_groups = runner.kv_cache_config.kv_cache_groups
    selected: dict[str, set[str]] = {}
    for group in groups:
        for attention in group:
            group_id = attention.kv_cache_group_id
            if not 0 <= group_id < len(cache_groups):
                raise RuntimeError(f"Invalid attention KV cache group {group_id}")
            cache_group = cache_groups[group_id]
            if not attention.layer_names:
                raise RuntimeError(f"Empty attention layer list for KV cache group {group_id}")
            try:
                specs = [cache_group.kv_cache_specs[name] for name in attention.layer_names]
            except KeyError as error:
                raise RuntimeError(
                    f"Layer {error} missing from KV cache group {group_id}"
                ) from error
            kind = get_kv_cache_kind(cache_group.manager_config, specs).value
            selected.setdefault(kind, set()).add(attention.backend.get_name())
    return {kind: sorted(names) for kind, names in selected.items()}


def collect_legacy_attention_by_kind(runner: Any) -> dict[str, list[str]]:
    """Report the selected attention backends by KV cache spec kind."""
    groups = getattr(runner, "attn_groups", ())
    if not groups:
        return {}

    from vllm.v1.kv_cache_interface import get_kv_cache_spec_kind

    selected: dict[str, set[str]] = {}
    for group in groups:
        for attention in group:
            kind = get_kv_cache_spec_kind(attention.kv_cache_spec).value
            selected.setdefault(kind, set()).add(attention.backend.get_name())
    return {kind: sorted(names) for kind, names in selected.items()}
