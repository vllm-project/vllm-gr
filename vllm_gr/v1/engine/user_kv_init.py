# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bind the opt-in User KV directory to the ready EngineCore."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_gr.v1.core.user_kv_cache import UserKVCache

if TYPE_CHECKING:
    from vllm_gr.config.models import GRConfig

logger = init_logger(__name__)


def init_user_kv_cache(engine: Any, config: GRConfig) -> None:
    """Validate native storage before probing captured graphs or binding the directory."""
    from vllm_gr.platforms import get_current_gr_platform

    manager = engine.scheduler.kv_cache_manager
    groups = manager.kv_cache_config.kv_cache_groups
    block_size = engine.scheduler.cache_config.block_size
    attention = getattr(engine.vllm_config, "attention_config", None)
    if len(groups) != 1:
        raise ValueError("gr.user_kv requires one dense KV group with native prefix caching")
    group = groups[0]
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
    max_users = config.user_kv.max_users
    max_blocks = config.user_kv.max_blocks
    assert max_users is not None and max_blocks is not None
    if max_blocks >= manager.block_pool.num_gpu_blocks - 1:
        raise ValueError("gr.user_kv.max_blocks must leave native KV capacity available")
    platform = get_current_gr_platform(required=False)
    policy = platform.get_user_kv_graph_policy(engine.model_executor)
    if config.beam_max_width is None:
        raise ValueError("gr.user_kv requires a configured Beam width")
    batch_sizes = config.deployment.beam_batch_sizes
    policy.validate_deployment(config.beam_max_width, batch_sizes)
    # Each populate row needs a distinct user and one complete history page.
    writable_sizes = tuple(size for size in batch_sizes if size <= min(max_users, max_blocks))
    if writable_sizes != batch_sizes:
        try:
            policy.validate_deployment(config.beam_max_width, writable_sizes)
        except ValueError:
            logger.warning(
                "gr.user_kv has no graph-supported populate batch within max_users=%d "
                "and max_blocks=%d",
                max_users,
                max_blocks,
            )
    engine.scheduler._gr_user_kv_cache = UserKVCache(manager, config.user_kv, block_size, policy)
