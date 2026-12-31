# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bind the opt-in User KV directory to the ready EngineCore."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_gr.v1.core.native_kv_adapter import get_num_hybrid_blocks_to_allocate
from vllm_gr.v1.core.user_kv_cache import (
    EagerUserKVPolicy,
    HistoryLayout,
    UserKVCache,
    UserKVGraphPolicy,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from vllm_gr.config.models import GRConfig


def _hybrid_history_layout(
    groups: list[KVCacheGroup], attention_group_id: int, block_size: int
) -> HistoryLayout:
    """Require one internal Prefill checkpoint per state group, on a common token grid."""
    state_group_ids = tuple(i for i in range(len(groups)) if i != attention_group_id)
    alignments = set()
    for group_id in state_group_ids:
        group = groups[group_id]
        params = group.manager_config.params
        if (
            not isinstance(params, MambaManager.Params)
            or not params.enable_prefix_caching
            or params.num_speculative_blocks
            or params.num_prefill_checkpoint_blocks != 1
            or params.prefill_checkpoint_alignment is None
            or group.host_resident
            or group.block_size != block_size
        ):
            raise ValueError("gr.user_kv requires recurrent groups with native state checkpoints")
        alignments.add(params.prefill_checkpoint_alignment)
    if len(alignments) != 1:
        raise ValueError("gr.user_kv requires one state checkpoint alignment for all groups")
    return HistoryLayout(attention_group_id, state_group_ids, alignments.pop())


def _validate_smallest_history(
    manager: KVCacheManager, layout: HistoryLayout, block_size: int, max_blocks: int
) -> None:
    """Reject limits under which no history can be saved and then reused."""
    max_model_len = manager.max_model_len
    pages = cdiv(layout.alignment, block_size)
    states = len(layout.state_group_ids)
    min_blocks = pages + states
    if max_blocks < min_blocks:
        raise ValueError(
            f"gr.user_kv.max_blocks={max_blocks} cannot hold one history. "
            f"The smallest history needs {min_blocks} blocks"
        )
    # Reuse needs two tokens after the checkpoint, and Beam admission keeps every
    # request below max_model_len.
    min_model_len = layout.alignment + 3
    if max_model_len < min_model_len:
        raise ValueError(
            f"gr.user_kv saves histories in steps of {layout.alignment} tokens, which requires "
            f"max_model_len >= {min_model_len}, got {max_model_len}. "
            "Increase max_model_len or set a smaller prefix_match_unit"
        )
    # The history and the request that saves or reuses it hold blocks together.
    # Take the shortest prompts and one output token, which needs no lookahead.
    request_id = "user-kv-startup"
    populate = states + get_num_hybrid_blocks_to_allocate(
        manager, request_id, layout.alignment + 1, 0, lookahead=0
    )
    # Only the hit's length matters here. A pinned block is never evictable.
    pinned = [KVCacheBlock(block_id=1, ref_cnt=1)] * pages
    reuse = min_blocks + get_num_hybrid_blocks_to_allocate(
        manager,
        request_id,
        layout.alignment + 2,
        layout.alignment,
        lookahead=0,
        computed_blocks=(pinned,) * (states + 1),
    )
    usable = manager.block_pool.num_gpu_blocks - 1
    if max(populate, reuse) > usable:
        raise ValueError(
            f"gr.user_kv needs {max(populate, reuse)} native KV blocks to save and reuse the "
            f"smallest history, but only {usable} are available. Increase the KV cache memory"
        )


def init_user_kv_cache(engine: Any, config: GRConfig) -> None:
    """Validate native storage before probing captured graphs or binding the directory."""
    from vllm_gr.platforms import get_current_gr_platform

    manager = engine.scheduler.kv_cache_manager
    groups = manager.kv_cache_config.kv_cache_groups
    block_size = engine.scheduler.cache_config.block_size
    attention = getattr(engine.vllm_config, "attention_config", None)
    mapping = getattr(engine.scheduler, "beam_kv_cache_mapping", None)
    if mapping is None and len(groups) != 1:
        raise ValueError("gr.user_kv requires one dense KV group with native prefix caching")
    group = groups[0 if mapping is None else mapping.full_attention_group_id]
    if (
        group.manager_cls is not FullAttentionManager
        or group.host_resident
        or group.block_size != block_size
        or getattr(attention, "use_non_causal", None) is not False
        or not manager.enable_caching
    ):
        raise ValueError("gr.user_kv requires one dense KV group with native prefix caching")
    specs = group.kv_cache_specs
    first = next(iter(specs.values()), None)
    if (
        type(first) is not AttentionSpec
        or first.cache_role is not None
        or first.tokens_per_state != 1
        or first.block_size != block_size
        or any(spec != first for spec in specs.values())
    ):
        raise ValueError("gr.user_kv requires one dense KV group with uniform attention layers")
    max_blocks = config.user_kv.max_blocks
    assert max_blocks is not None
    if max_blocks >= manager.block_pool.num_gpu_blocks - 1:
        raise ValueError("gr.user_kv.max_blocks must leave native KV capacity available")
    layout = None
    policy: UserKVGraphPolicy
    if mapping is not None:
        # Startup validation admits hybrid User KV only without captured graphs.
        layout = _hybrid_history_layout(groups, mapping.full_attention_group_id, block_size)
        _validate_smallest_history(manager, layout, block_size, max_blocks)
        policy = EagerUserKVPolicy()
    else:
        platform = get_current_gr_platform(required=False)
        policy = platform.get_user_kv_graph_policy(engine.model_executor)
    engine.scheduler._gr_user_kv_cache = UserKVCache(
        manager, config.user_kv, block_size, policy, layout
    )
