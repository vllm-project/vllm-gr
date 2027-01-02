# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bind the User KV directory or the hybrid prefix cache to the ready EngineCore."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_gr.v1.core.hybrid_prefix_cache import HybridPrefixCache
from vllm_gr.v1.core.prefill_planner import PrefillPlanner
from vllm_gr.v1.core.user_kv_cache import HistoryLayout, UserKVCache

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from vllm_gr.config.models import GRConfig

logger = init_logger(__name__)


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
            raise ValueError(
                "Hybrid Beam state reuse requires a GDN backend with native state checkpoints. "
                "Use another GDN backend, or turn off gr.user_kv and prefix caching "
                "(--no-enable-prefix-caching)"
            )
        alignments.add(params.prefill_checkpoint_alignment)
    if len(alignments) != 1:
        raise ValueError(
            "Hybrid Beam state reuse requires one state checkpoint alignment for all groups. "
            "Turn off gr.user_kv and prefix caching (--no-enable-prefix-caching)"
        )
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
    required = PrefillPlanner(manager, block_size, hybrid=True).smallest_history_blocks(layout)
    usable = manager.block_pool.num_gpu_blocks - 1
    if required > usable:
        raise ValueError(
            f"gr.user_kv needs {required} native KV blocks to save and reuse the "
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
    if mapping is not None:
        layout = _hybrid_history_layout(groups, mapping.full_attention_group_id, block_size)
        _validate_smallest_history(manager, layout, block_size, max_blocks)
    platform = get_current_gr_platform(required=False)
    policy = platform.get_user_kv_admission_policy(engine.model_executor)
    engine.scheduler._gr_user_kv_cache = UserKVCache(
        manager, config.user_kv, block_size, policy, layout
    )


def init_hybrid_prefix_cache(engine: Any) -> None:
    """Let hybrid Beam requests use the native prefix cache, once its groups are validated."""
    from vllm_gr.v1.core.sched.beam_async_scheduler import _prefill_token_budget

    scheduler = engine.scheduler
    manager = scheduler.kv_cache_manager
    groups = manager.kv_cache_config.kv_cache_groups
    block_size = scheduler.cache_config.block_size
    attention_group_id = scheduler.beam_kv_cache_mapping.full_attention_group_id
    group = groups[attention_group_id]
    if (
        group.manager_cls is not FullAttentionManager
        or group.host_resident
        or group.block_size != block_size
    ):
        raise ValueError(
            "Hybrid Beam prefix caching requires one dense attention KV group. "
            "Set enable_prefix_caching=False (--no-enable-prefix-caching)"
        )
    layout = _hybrid_history_layout(groups, attention_group_id, block_size)
    cache = HybridPrefixCache(manager, layout, block_size)
    scheduler._gr_hybrid_prefix_cache = cache
    # Beam admission keeps every prompt below max_model_len, with at least one output token.
    longest = min(manager.max_model_len - 1, _prefill_token_budget(scheduler))
    if longest < cache.min_prompt_tokens:
        logger.warning(
            "Hybrid Beam prefix caching cannot save any prefix: it needs prompts of at least %d "
            "tokens, but max_model_len and the scheduler token limits allow %d.",
            cache.min_prompt_tokens,
            longest,
        )
    else:
        logger.info(
            "Hybrid Beam prefix caching saves states every %d tokens, for prompts of at least "
            "%d tokens.",
            block_size,
            cache.min_prompt_tokens,
        )
