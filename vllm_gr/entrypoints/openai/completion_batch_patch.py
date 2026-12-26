# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run a prompt list as one fixed-size beam batch on the completions route.

The completions route expands a prompt list into one engine request per prompt,
so k prompts become k beam sessions the engine runs one after another, even
though the V1 engine runs the members of one logical batch in a single forward.

Check the caller's prompt count against gr.beam_batch_sizes before routing.
An unlisted count is a client error. An admitted list can use upstream's
per-prompt fallback only when the deployment also allows singletons.

Explicit per-prompt Trie selectors and excluded_sids use the same path for a
single prompt. Their form is checked before routing; EngineCore admission
checks their values against the loaded Tries and the model. On a batch decline
they follow upstream's per-prompt Beam calls. A Beam completion's top-level or
misspelled excluded_sids is refused rather than ignored, and a GR Beam completion
also refuses any other vllm_xargs key it does not read; other completions keep
upstream's pass-through.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import aclosing
from http import HTTPStatus
from itertools import repeat
from typing import TYPE_CHECKING

from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.api_utils import get_max_tokens
from vllm.renderers.inputs.preprocess import prompt_to_seq

from vllm_gr.config import GRConfig
from vllm_gr.entrypoints.beam_search.exceptions import (
    BeamSearchPrefillBudgetError,
    BeamSearchRequestError,
)
from vllm_gr.entrypoints.beam_search.input_processor import normalize_excluded_sids
from vllm_gr.entrypoints.beam_search.request_params import resolve_request_widths
from vllm_gr.entrypoints.openai.protocol import misplaced_excluded_sids, shown_key
from vllm_gr.logger import init_logger
from vllm_gr.v1.beam.admission import (
    active_sequence_limit,
    beam_limits,
    decode_budget_error,
    validate_gr_batch_size,
)
from vllm_gr.v1.beam.batch_contracts import SUPPORTED_BEAM_BATCH_SIZES

if TYPE_CHECKING:
    import numpy as np
    from fastapi import Request
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.outputs import RequestOutput

    from vllm_gr.sampling_params import BeamSearchParams

logger = init_logger(__name__)

_COMPLETION_BATCH_PATCH_MARKER = "_vllm_gr_completion_batch_patch"

# Filled in by ``patch_completion_batch``. Kept module-level so the wrapper has
# exactly one referent: the function object the route resolved when it was
# installed, not whatever the class attribute holds later.
_original_create_completion = None


def _batch_size(serving, request: CompletionRequest) -> int | None:
    """Count GR Beam prompts before upstream can split a list into singletons."""
    if not request.use_beam_search:
        return None
    # Bytes prompts carry their own embeddings and are rejected deeper in as
    # unsupported; count them as unclaimed rather than as a batch.
    if request.prompt_embeds is not None:
        return None
    vllm_config = getattr(serving.engine_client, "vllm_config", None)
    # Only Beam-configured engines own persistent sessions.
    if GRConfig.from_vllm_config(vllm_config).beam_max_width is None:
        return None
    try:
        count = len(prompt_to_seq(request.prompt))
    except (AttributeError, TypeError):
        return None
    return count or None


def _internal_error_response(serving, message: str) -> ErrorResponse:
    # Reached only when the frontend contradicts itself; a server-side defect
    # must not be answered as a caller mistake.
    return serving.create_error_response(
        message, err_type="InternalServerError", status_code=HTTPStatus.INTERNAL_SERVER_ERROR
    )


def _effective_budgets(serving, request: CompletionRequest, engine_inputs: list) -> list[int]:
    """Resolve each input's generation budget the way the upstream body does."""
    max_model_len = serving.model_config.max_model_len
    return [
        get_max_tokens(
            max_model_len,
            request.max_tokens,
            serving._extract_prompt_len(engine_input),
            serving.default_sampling_params,
            serving.override_max_tokens,
            truncate_prompt_tokens=request.truncate_prompt_tokens,
        )
        for engine_input in engine_inputs
    ]


def _batch_decline_reason(
    serving, engine_inputs: list, batch_params: BeamSearchParams
) -> str | None:
    """Why this rendered list cannot run as one session, or None if it can.

    The scheduler checks the uncached Prefill footprint before dispatching
    a batch whose cold prompt lengths exceed the budget.
    """
    config = serving.engine_client.vllm_config
    scheduler = config.scheduler_config
    token_budget = scheduler.max_num_batched_tokens
    scheduled_limit = getattr(scheduler, "max_num_scheduled_tokens", None)
    if scheduled_limit is not None:
        token_budget = min(token_budget, scheduled_limit)
    # Only the begin token is appended to the prompt before Prefill.
    reserved = int(batch_params.begin_token is not None)
    total = sum(
        serving._extract_prompt_len(engine_input) + reserved for engine_input in engine_inputs
    )
    cache = getattr(config, "cache_config", None)
    if not getattr(cache, "enable_prefix_caching", False) and total > token_budget:
        return f"Prefill tokens {total} exceed the scheduling budget {token_budget}"

    limits = beam_limits(config)
    if limits.max_decode_rows is None:
        return None
    params = resolve_request_widths(GRConfig.from_vllm_config(config), batch_params, limits=limits)
    return decode_budget_error(
        limits,
        batch_size=len(engine_inputs),
        steps=params.max_tokens - reserved - int(params.end_token is not None),
        beam_width=params.beam_width,
        dynamic_beam_widths=params.dynamic_beam_widths,
    )


async def _create_completion_batched(
    self,
    request: CompletionRequest,
    raw_request: Request | None,
    engine_inputs: list,
    batch_params: BeamSearchParams,
    excluded_sids: list[np.ndarray | None] | None = None,
) -> object:
    """Run one session holding every input and convert the result once."""
    request_id = f"cmpl-{self._base_request_id(raw_request, request.request_id)}"
    logger.info(
        "Beam batch session request_id=%s prompts=%d",
        request_id,
        len(engine_inputs),
    )
    created_time = int(time.time())

    request_metadata = RequestResponseMetadata(request_id=request_id)
    if raw_request:
        raw_request.state.request_metadata = request_metadata

    lora_request = self._maybe_get_adapters(request)

    trace_headers = (
        None if raw_request is None else await self._get_trace_headers(raw_request.headers)
    )
    for index, engine_input in enumerate(engine_inputs):
        self._log_inputs(
            f"{request_id}-{index}",
            engine_input,
            params=batch_params,
            lora_request=lora_request,
        )
    # One logical batch runs under the request id the caller already sees, so
    # the single-session case keeps the identifiers it had before this patch.
    generator = self.beam_search(
        prompt=engine_inputs,
        request_id=request_id,
        params=batch_params,
        lora_request=lora_request,
        trace_headers=trace_headers,
        session_id=self._get_session_id(request, raw_request),
        priority=self._get_priority(request, raw_request),
        data_parallel_rank=self._get_data_parallel_rank(raw_request),
        trie_ids=(getattr(request, "vllm_xargs", None) or {}).get("trie_ids"),
        excluded_sids=excluded_sids,
    )
    try:
        async with aclosing(generator):
            final_res_batch: list[RequestOutput] = [res async for res in generator]
    except asyncio.CancelledError:
        # Match upstream non-streaming completions at the HTTP adapter boundary:
        # iterator cleanup precedes this error response, not a successful result.
        # Engine/client cancellation propagation remains unchanged.
        return self.create_error_response("Client disconnected")

    expected = len(engine_inputs)
    if len(final_res_batch) != expected:
        return _internal_error_response(
            self, f"beam session returned {len(final_res_batch)} outputs for {expected} prompts"
        )
    for index, final_res in enumerate(final_res_batch):
        if final_res.prompt is None:
            final_res.prompt = self._extract_prompt_text(engine_inputs[index])

    return self.request_output_to_completion_response(
        final_res_batch,
        request,
        request_id,
        created_time,
        self.models.model_name(lora_request),
        self.renderer.tokenizer,
        request_metadata,
    )


async def _decline(
    serving,
    request: CompletionRequest,
    raw_request: Request | None,
    exclusions: list[np.ndarray | None] | None,
    count: int,
    reason: str,
) -> object:
    """Delegate a declined batch while preserving per-prompt selectors."""
    sizes = GRConfig.from_vllm_config(serving.engine_client.vllm_config).deployment.beam_batch_sizes
    if 1 not in sizes:
        return serving.create_error_response(
            f"{reason}. Per-prompt fallback requires 1 in gr.beam_batch_sizes={list(sizes)}.",
            err_type="BadRequestError",
            status_code=HTTPStatus.BAD_REQUEST,
        )
    logger.info(
        "Beam batch declined request_id=%s prompts=%d reason=%s",
        request.request_id,
        count,
        reason,
    )
    return await _delegate_completion(serving, request, raw_request, exclusions)


def _excluded_sids_per_prompt(
    request, *, supported: bool, vocab_size: int | None = None
) -> list[np.ndarray | None] | None:
    """Normalize each prompt's SIDs from ``vllm_xargs``.

    The value holds one list per prompt, also for a single prompt; null means no list.
    """
    value = (getattr(request, "vllm_xargs", None) or {}).get("excluded_sids")
    if value is None:
        return None
    if (
        not isinstance(value, (list, tuple))
        or len(value) != len(prompt_to_seq(request.prompt))
        or any(entry is not None and not isinstance(entry, (list, tuple)) for entry in value)
    ):
        raise BeamSearchRequestError("excluded_sids must contain one list per prompt")
    return [
        normalize_excluded_sids(
            entry, prompt_index=index, supported=supported, vocab_size=vocab_size
        )
        for index, entry in enumerate(value)
    ]


async def _delegate_completion(serving, request, raw_request, exclusions):
    from vllm_gr.entrypoints.openai.beam_search_patch import _COMPLETION_PROMPTS

    trie_ids = (getattr(request, "vllm_xargs", None) or {}).get("trie_ids")
    records = None
    if trie_ids is not None or exclusions is not None:
        records = enumerate(zip(trie_ids or repeat(None), exclusions or repeat(None)))
    token = _COMPLETION_PROMPTS.set(records)
    try:
        assert _original_create_completion is not None
        return await _original_create_completion(serving, request, raw_request)
    finally:
        _COMPLETION_PROMPTS.reset(token)


# Every vllm_xargs key a GR Beam completion reads: to_beam_search_params, the
# per-prompt keys below, and upstream's GenerateBaseServing._get_session_id.
_BEAM_XARGS = frozenset(
    "begin_token end_token catalog_strategy dynamic_beam_widths per_parent_beam_widths "
    "result_width trie_ids excluded_sids session_id".split()
)


async def create_completion_batch_dispatch(
    self, request: CompletionRequest, raw_request: Request | None = None
) -> object:
    """Route a completion request to the batched or the original handler."""
    # Only Beam reads excluded_sids; other completions keep upstream's handling of extra keys.
    misplaced = request.use_beam_search and misplaced_excluded_sids(
        getattr(request, "model_extra", None), getattr(request, "vllm_xargs", None)
    )
    if misplaced:
        return self.create_error_response(
            misplaced, err_type="BadRequestError", status_code=HTTPStatus.BAD_REQUEST
        )
    xargs = getattr(request, "vllm_xargs", None) or {}
    unknown = sorted(set(xargs) - _BEAM_XARGS)
    if (
        unknown
        and request.use_beam_search
        and GRConfig.from_vllm_config(self.engine_client.vllm_config).beam_max_width is not None
    ):
        # A misspelled key would otherwise be dropped and the request run without it.
        return self.create_error_response(
            f"vllm_xargs key {shown_key(unknown[0])} is not supported by GR Beam completions; "
            f"they accept {', '.join(sorted(_BEAM_XARGS))}",
            err_type="BadRequestError",
            status_code=HTTPStatus.BAD_REQUEST,
        )
    trie_ids = xargs.get("trie_ids")
    excluded_sids = xargs.get("excluded_sids")
    exclusions = None
    if trie_ids is not None or excluded_sids is not None:
        name = "trie_ids" if trie_ids is not None else "excluded_sids"
        config = GRConfig.from_vllm_config(self.engine_client.vllm_config)
        if (
            not request.use_beam_search
            or request.prompt_embeds is not None
            or config.beam_max_width is None
        ):
            return self.create_error_response(
                f"{name} requires GR Beam completion with token or text prompts",
                err_type="BadRequestError",
                status_code=HTTPStatus.BAD_REQUEST,
            )
        if trie_ids is not None and (
            not isinstance(trie_ids, (list, tuple))
            or len(trie_ids) != len(prompt_to_seq(request.prompt))
            or any(type(value) is not int or value < 0 for value in trie_ids)
        ):
            return self.create_error_response(
                "trie_ids must contain one nonnegative integer per prompt",
                err_type="BadRequestError",
                status_code=HTTPStatus.BAD_REQUEST,
            )
    count = _batch_size(self, request)
    if count is not None:
        try:
            validate_gr_batch_size(GRConfig.from_vllm_config(self.engine_client.vllm_config), count)
        except ValueError as error:
            return self.create_error_response(
                str(error), err_type="BadRequestError", status_code=HTTPStatus.BAD_REQUEST
            )
    if excluded_sids is not None:
        # Converted only once the batch size is known to be served.
        try:
            # Every route below, including the per-prompt fallback, reuses these arrays.
            vllm_config = self.engine_client.vllm_config
            supported = beam_limits(vllm_config).supports_sid_exclusions
            exclusions = _excluded_sids_per_prompt(
                request,
                supported=supported,
                vocab_size=int(vllm_config.model_config.get_vocab_size()) if supported else None,
            )
        except BeamSearchRequestError as error:
            return self.create_error_response(
                str(error), err_type="BadRequestError", status_code=HTTPStatus.BAD_REQUEST
            )
    if count is None:
        return await _delegate_completion(self, request, raw_request, exclusions)
    if count == 1 and ((trie_ids is None and excluded_sids is None) or request.stream):
        return await _delegate_completion(self, request, raw_request, exclusions)
    if request.stream:
        return await _decline(
            self, request, raw_request, exclusions, count, "streaming uses per-prompt Beam"
        )

    result = await self.render_completion_request(request)
    if isinstance(result, ErrorResponse):
        return result
    engine_inputs = result
    if len(engine_inputs) != count:
        # Everything below -- one session and one output per prompt -- rests on
        # the renderer agreeing with the count taken off the request.
        return _internal_error_response(
            self, f"render produced {len(engine_inputs)} inputs for {count} prompts"
        )

    scheduler = self.engine_client.vllm_config.scheduler_config
    max_active = active_sequence_limit(scheduler, default=max(SUPPORTED_BEAM_BATCH_SIZES))
    if count > max_active:
        return await _decline(
            self,
            request,
            raw_request,
            exclusions,
            count,
            f"prompt count {count} exceeds the sequence capacity {max_active}",
        )

    budgets = _effective_budgets(self, request, engine_inputs)
    if len(set(budgets)) != 1:
        # A session shares one budget. Keep each prompt's requested length.
        return await _decline(
            self,
            request,
            raw_request,
            exclusions,
            count,
            f"generation budgets differ across prompts: {budgets}",
        )
    batch_params = request.to_beam_search_params(budgets[0], self.default_sampling_params)
    reason = _batch_decline_reason(self, engine_inputs, batch_params)
    if reason is not None:
        # Delegating re-renders. Trading that for a simpler single-session
        # route is deliberate here; the split planner is a separate change.
        return await _decline(self, request, raw_request, exclusions, count, reason)

    try:
        return await _create_completion_batched(
            self, request, raw_request, engine_inputs, batch_params, exclusions
        )
    except BeamSearchPrefillBudgetError as error:
        if count == 1:
            raise
        return await _decline(self, request, raw_request, exclusions, count, str(error))


def patch_completion_batch() -> None:
    """Claim ``_create_completion`` for supported beam prompt lists.

    The route calls this attribute, so replacing it is enough and the
    kv-transfer cleanup wrapped around it upstream keeps applying.
    """
    global _original_create_completion

    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion

    current = OpenAIServingCompletion._create_completion
    if getattr(current, _COMPLETION_BATCH_PATCH_MARKER, False):
        return
    _original_create_completion = current
    setattr(create_completion_batch_dispatch, _COMPLETION_BATCH_PATCH_MARKER, True)
    OpenAIServingCompletion._create_completion = create_completion_batch_dispatch


def validate_completion_batch_patch() -> str | None:
    """Verify the batch route is installed and the upstream seam still exists.

    Fail-closed on the surface the batch path calls. Instance attributes set by
    ``__init__`` (``models``, ``renderer``, ``model_config``, the sampling
    defaults) cannot be read off the class and are left to lookup.
    """
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion

    if OpenAIServingCompletion._create_completion is not create_completion_batch_dispatch:
        return "OpenAIServingCompletion._create_completion is not the batch dispatch"
    missing = tuple(
        name
        for name in (
            "render_completion_request",
            "create_error_response",
            "request_output_to_completion_response",
            "_base_request_id",
            "_maybe_get_adapters",
            "_extract_prompt_len",
            "_extract_prompt_text",
            "_log_inputs",
            "_get_trace_headers",
            "_get_session_id",
            "_get_priority",
            "_get_data_parallel_rank",
            "beam_search",
        )
        if not hasattr(OpenAIServingCompletion, name)
    )
    if missing:
        return f"OpenAIServingCompletion is missing {', '.join(missing)}"
    return None
