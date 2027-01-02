# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Select an engine-local scheduler for Beam and dense ranking engines."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.config.execution import (
    validate_gr_core_backend,
    validate_gr_execution_config,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

GR_ASYNC_SCHEDULER = "vllm_gr.v1.core.sched.gr_scheduler.GRAsyncScheduler"
RANKING_SCHEDULER = "vllm_gr.v1.core.sched.ranking_scheduler.RankingScheduler"
ASYNC_RANKING_SCHEDULER = "vllm_gr.v1.core.sched.ranking_scheduler.AsyncRankingScheduler"


def select_gr_scheduler(config: VllmConfig) -> None:
    """Select the Beam or dense-ranking scheduler for this engine; keep native otherwise."""
    gr = GRConfig.from_vllm_config(config)
    if _is_ranking_model(config):
        validate_ranking_gr_config(gr)
        _validate_ranking_prefill(config)
        _select_ranking_scheduler(config)
        # Direct EngineCore callers can bypass EngineArgs. Keep worker startup
        # and readiness checks on the same path as the ranking scheduler.
        if gr.beam_max_width is not None or gr.attention_backend is not None:
            config.additional_config = dict(config.additional_config)
            config.additional_config.pop("vllm_gr_limits", None)
            GRConfig().write_to_vllm_config(config)
        return
    if gr.beam_max_width is None:
        if gr.attention_backend is GRAttentionBackend.CUSTOM:
            validate_gr_core_backend(config)
        return
    validate_gr_execution_config(config)

    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    from vllm_gr.v1.core.sched.gr_scheduler import GRAsyncScheduler

    scheduler = config.scheduler_config
    try:
        selected = scheduler.get_scheduler_cls()
    except (ImportError, AttributeError) as exc:
        raise ValueError(
            f"Cannot resolve {scheduler.scheduler_cls!r}. GR Beam requires the standard "
            "vLLM AsyncScheduler or a platform-provided GR composition. "
            "Disable the custom scheduler policy or run without Beam."
        ) from exc
    if selected is AsyncScheduler or selected is GRAsyncScheduler:
        path = GR_ASYNC_SCHEDULER
    else:
        path = _platform_scheduler_path(selected)

    if scheduler.scheduler_cls != path:
        # Other engines may share the caller's SchedulerConfig.
        beam_scheduler = copy(scheduler)
        beam_scheduler.scheduler_cls = path
        config.scheduler_config = beam_scheduler


def _is_ranking_model(config: VllmConfig) -> bool:
    from vllm_gr.models.registry import ranking_gr_model

    return ranking_gr_model(config)


def validate_ranking_gr_config(gr: GRConfig) -> None:
    """Reject incompatible settings before discarding the packaged Beam profile."""
    if gr.deployment.beam_only:
        raise ValueError("Dense ranking is incompatible with gr.beam_only=True")
    if gr.user_kv.enabled:
        raise ValueError("Dense ranking does not support gr.user_kv.enabled=True")


def _validate_ranking_prefill(config: VllmConfig) -> None:
    """Ranking scores the full prompt in one step, including its candidate suffix."""
    if config.scheduler_config.enable_chunked_prefill is not False:
        raise ValueError("Dense ranking requires enable_chunked_prefill=False")
    if config.cache_config.enable_prefix_caching is not False:
        raise ValueError("Dense ranking requires enable_prefix_caching=False")
    for owner in (config, config.scheduler_config):
        resolver = getattr(owner, "resolve_unchunked_prefill", None)
        if callable(resolver):
            resolver()
            break
    scheduler = config.scheduler_config
    model_len = config.model_config.max_model_len
    if scheduler.max_num_batched_tokens < model_len:
        raise ValueError(
            "Dense ranking disables chunked prefill, so max_num_batched_tokens "
            f"({scheduler.max_num_batched_tokens}) must be at least "
            f"max_model_len ({model_len})"
        )


def _select_ranking_scheduler(config: VllmConfig) -> None:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_gr.v1.core.sched.ranking_scheduler import (
        AsyncRankingScheduler,
        RankingScheduler,
    )

    scheduler = config.scheduler_config
    try:
        selected = scheduler.get_scheduler_cls()
    except (ImportError, AttributeError) as exc:
        raise ValueError(
            f"Cannot resolve {scheduler.scheduler_cls!r}. Dense ranking requires the standard "
            "vLLM Scheduler or AsyncScheduler."
        ) from exc
    if selected is Scheduler or selected is RankingScheduler:
        path = RANKING_SCHEDULER
    elif selected is AsyncScheduler or selected is AsyncRankingScheduler:
        path = ASYNC_RANKING_SCHEDULER
    else:
        raise ValueError(
            f"Dense ranking requires the standard vLLM Scheduler or AsyncScheduler, got {selected!r}."
        )

    if scheduler.scheduler_cls != path:
        # Other engines may share the caller's SchedulerConfig.
        ranking_scheduler = copy(scheduler)
        ranking_scheduler.scheduler_cls = path
        config.scheduler_config = ranking_scheduler


def _platform_scheduler_path(selected: type) -> str:
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from vllm_gr.platforms import get_current_gr_platform
    from vllm_gr.v1.core.sched.gr_scheduler import GRSchedulerMixin

    platform = get_current_gr_platform(required=False)
    target = platform.get_gr_scheduler_cls(selected)
    if target is None:
        raise ValueError(
            f"GR Beam requires the standard vLLM AsyncScheduler or a platform-provided GR "
            f"composition, got {selected!r}. Disable the custom scheduler policy or run without Beam."
        )

    # Require the GR entry point and preserve the vendor pass reached via super().
    if (
        not isinstance(target, type)
        or len(target.__bases__) != 2
        or target.__bases__[0] is not GRSchedulerMixin
        or selected not in (target, target.__bases__[1])
        or getattr(target, "schedule", None) is not GRSchedulerMixin.schedule
    ):
        raise ValueError(f"Invalid GR scheduler composition {target!r} for {selected!r}")

    path = f"{target.__module__}.{target.__qualname__}"
    try:
        resolved = resolve_obj_by_qualname(path)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Cannot import platform GR scheduler {path!r}") from exc
    if resolved is not target:
        raise ValueError(f"Platform GR scheduler {path!r} does not resolve to {target!r}")
    return path
