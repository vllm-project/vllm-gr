# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import functools
from collections.abc import AsyncGenerator, Iterator, Mapping, Sequence
from contextlib import aclosing
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from vllm.inputs import EngineInput
    from vllm.lora.request import LoRARequest
    from vllm.outputs import RequestOutput
    from vllm.sampling_params import BeamSearchParams

    from vllm_gr.entrypoints.beam_search.protocol import ExcludedSids

# Per-prompt (index, (trie_id, excluded_sids)) records a split completion hands to its prompts.
_COMPLETION_PROMPTS: ContextVar[
    Iterator[tuple[int, tuple[int | None, np.ndarray | None]]] | None
] = ContextVar("completion_prompts", default=None)
_BEAM_PREFLIGHT_COUNT: ContextVar[int | None] = ContextVar("gr_beam_preflight_count", default=None)
_BEAM_PREFLIGHT_PATCH_MARKER = "_vllm_gr_beam_render_admission"


def beam_search_dispatch(
    self,
    prompt: EngineInput | Sequence[EngineInput],
    request_id: str,
    params: BeamSearchParams,
    lora_request: LoRARequest | None = None,
    trace_headers: Mapping[str, str] | None = None,
    session_id: str | None = None,
    priority: int = 0,
    data_parallel_rank: int | None = None,
    *,
    trie_ids: list[int] | tuple[int, ...] | None = None,
    excluded_sids: ExcludedSids | None = None,
) -> AsyncGenerator[RequestOutput, None]:
    """Route upstream OpenAI Beam calls exclusively to GR V1.

    Chat/Completion still call ``self.beam_search``; that upstream name is
    only an adapter to ``beam_search``, never a separate token loop.
    ``prompt`` may be a sequence for one fixed V1 batch.
    """
    # Capture at generator creation, not iteration: upstream may consume the
    # per-prompt generators concurrently or after returning a streaming response.
    records = _COMPLETION_PROMPTS.get()
    caller_prompt = None
    if trie_ids is None and excluded_sids is None and records is not None:
        record = next(records, None)
        if record is None:
            raise RuntimeError("the completion fallback made more Beam calls than prompts")
        index, (trie_id, sids) = record
        trie_ids = None if trie_id is None else [trie_id]
        if sids is not None:
            from vllm_gr.entrypoints.beam_search.input_processor import (
                NormalizedExcludedSids,
            )

            excluded_sids = NormalizedExcludedSids((sids,))
            caller_prompt = index
    from vllm_gr.config.execution import require_beam_config
    from vllm_gr.entrypoints.openai.serving_engine import beam_search

    require_beam_config(getattr(self.engine_client, "vllm_config", None))
    extra = {"trie_ids": trie_ids, "excluded_sids": excluded_sids}
    outputs = beam_search(
        self,
        prompt=prompt,
        request_id=request_id,
        params=params,
        lora_request=lora_request,
        trace_headers=trace_headers,
        session_id=session_id,
        priority=priority,
        data_parallel_rank=data_parallel_rank,
        **{name: value for name, value in extra.items() if value is not None},
    )
    return outputs if caller_prompt is None else _naming_caller_prompt(outputs, caller_prompt)


async def _naming_caller_prompt(
    outputs: AsyncGenerator[RequestOutput, None], prompt: int
) -> AsyncGenerator[RequestOutput, None]:
    """Report an emptied prompt under the caller's index; its own session calls it prompt 0."""
    from vllm_gr.entrypoints.beam_search.exceptions import (
        BeamSearchEmptiedPromptError,
        failure_exception,
    )
    from vllm_gr.v1.beam.batch_contracts import emptied_prompt_failure

    async with aclosing(outputs):
        try:
            async for output in outputs:
                yield output
        except BeamSearchEmptiedPromptError as error:
            raise failure_exception(emptied_prompt_failure(prompt)) from error


def patch_beam_search():
    from vllm.entrypoints.generate.base.serving import GenerateBaseServing

    from vllm_gr.entrypoints.openai.completion_batch_patch import patch_completion_batch

    GenerateBaseServing.beam_search = beam_search_dispatch
    patch_completion_batch()
    patch_beam_render_admission()


def patch_beam_render_admission() -> None:
    from functools import wraps

    from vllm.entrypoints.generate.base.serving import GenerateBaseServing
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.renderers.inputs.preprocess import prompt_to_seq

    from vllm_gr.config import GRConfig

    preflight = GenerateBaseServing._preflight
    if not getattr(preflight, _BEAM_PREFLIGHT_PATCH_MARKER, False):

        @wraps(preflight)
        def preflight_with_beam_count(self, n=1):
            count = _BEAM_PREFLIGHT_COUNT.get()
            return preflight(self, n if count is None else count)

        setattr(preflight_with_beam_count, _BEAM_PREFLIGHT_PATCH_MARKER, True)
        GenerateBaseServing._preflight = preflight_with_beam_count

    def wrap(render, count_prompts):
        if getattr(render, _BEAM_PREFLIGHT_PATCH_MARKER, False):
            return render

        @wraps(render)
        async def render_with_beam_count(self, request, *args, **kwargs):
            active = (
                request.use_beam_search
                and GRConfig.from_vllm_config(self.engine_client.vllm_config).beam_max_width
                is not None
            )
            # Keep the original request, including changes made by the renderer.
            token = _BEAM_PREFLIGHT_COUNT.set(count_prompts(request) if active else None)
            try:
                return await render(self, request, *args, **kwargs)
            finally:
                _BEAM_PREFLIGHT_COUNT.reset(token)

        setattr(render_with_beam_count, _BEAM_PREFLIGHT_PATCH_MARKER, True)
        return render_with_beam_count

    OpenAIServingChat.render_chat_request = wrap(OpenAIServingChat.render_chat_request, lambda _: 1)
    OpenAIServingCompletion.render_completion_request = wrap(
        OpenAIServingCompletion.render_completion_request,
        lambda request: len(prompt_to_seq(request.prompt)) if request.prompt is not None else 1,
    )


def _completion_xargs_annotation():
    from typing import Annotated

    from pydantic import AfterValidator, WithJsonSchema

    return (
        Annotated[
            dict[str, str | int | float | list[Any] | None],
            AfterValidator(_upstream_values_except_excluded_sids),
            WithJsonSchema(_completion_xargs_schema()),
        ]
        | None
    )


@functools.cache
def _completion_xargs_schema() -> dict[str, Any]:
    """What a request may hold: only excluded_sids nests lists or takes null."""
    from typing import Annotated

    from pydantic import Field, TypeAdapter

    from vllm_gr.config import MAX_EXCLUDED_SIDS_PER_PROMPT
    from vllm_gr.config.models import CONSTRAINT_TABLE_MAX_DECODE_STEPS as SID_LENGTH
    from vllm_gr.v1.beam.sid_exclusions import SID_TOKEN_LIMIT

    token = Annotated[int, Field(ge=0, lt=SID_TOKEN_LIMIT)]
    sid = Annotated[list[token], Field(min_length=SID_LENGTH, max_length=SID_LENGTH)]
    prompt = Annotated[list[sid], Field(max_length=MAX_EXCLUDED_SIDS_PER_PROMPT)]
    return {
        "type": "object",
        "properties": {"excluded_sids": TypeAdapter(list[prompt | None] | None).json_schema()},
        "additionalProperties": _upstream_xargs_value().json_schema(),
    }


@functools.cache
def _upstream_xargs_value():
    from pydantic import StrictInt, TypeAdapter

    return TypeAdapter(str | int | float | list[StrictInt])


def _upstream_values_except_excluded_sids(xargs: dict[str, Any]) -> dict[str, Any]:
    """Hold every key but excluded_sids to the scalar or integer-list form."""
    from pydantic import ValidationError

    from vllm_gr.entrypoints.openai.protocol import misplaced_excluded_sids

    for key, value in xargs.items():
        if key == "excluded_sids":
            continue
        try:
            xargs[key] = _upstream_xargs_value().validate_python(value)
        except ValidationError:
            raise ValueError(
                misplaced_excluded_sids(None, {key: value})
                or f"vllm_xargs.{key} must be a string, a number or a list of integers"
            ) from None
    return xargs


def patch_sampling() -> None:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    from vllm_gr.entrypoints.openai.protocol import (
        refusing_chat_excluded_sids,
        to_beam_search_params,
    )

    ChatCompletionRequest.to_beam_search_params = to_beam_search_params
    CompletionRequest.to_beam_search_params = to_beam_search_params
    # Chat takes no excluded_sids, with or without Beam.
    ChatCompletionRequest.to_sampling_params = refusing_chat_excluded_sids(
        ChatCompletionRequest.to_sampling_params
    )
    # Upstream xargs takes scalars and flat lists of them; GR narrows lists
    # to integers (per-input selectors and per-stage widths) and lets
    # excluded_sids nest one list per prompt (or be null, read as absent).
    # The code reading excluded_sids checks its elements, so a bad entry gets
    # one message naming it.
    CompletionRequest.model_fields["vllm_xargs"].annotation = _completion_xargs_annotation()
    CompletionRequest.model_rebuild(force=True)


def validate_sampling_patch() -> str | None:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    from vllm_gr.entrypoints.openai.protocol import (
        refuses_chat_excluded_sids,
        to_beam_search_params,
    )

    for request_type in (ChatCompletionRequest, CompletionRequest):
        if getattr(request_type, "to_beam_search_params", None) is not to_beam_search_params:
            return f"{request_type.__name__}.to_beam_search_params is not installed"
    if not refuses_chat_excluded_sids(ChatCompletionRequest.to_sampling_params):
        return "ChatCompletionRequest.to_sampling_params does not refuse excluded_sids"
    field = CompletionRequest.model_fields.get("vllm_xargs")
    if field is None or field.annotation != _completion_xargs_annotation():
        return "CompletionRequest.vllm_xargs does not accept the GR list-valued extensions"
    return None


def patch_batch_and_fork() -> None:
    """Compatibility entry point for installing the V1 session hooks."""
    from vllm_gr.patch import install_engine_session_hooks

    install_engine_session_hooks()


def patch_engine_core_process_entrypoint() -> None:
    """Compatibility entry point for installing the spawned EngineCore wrapper."""
    from vllm_gr.v1.engine.engine_core_patch import (
        patch_engine_core_process_entrypoint as install_core_entrypoint,
    )

    install_core_entrypoint()


def _validate_beam_search_dispatch_patch() -> str | None:
    from vllm.entrypoints.generate.base.serving import GenerateBaseServing

    if GenerateBaseServing.beam_search is not beam_search_dispatch:
        return "GenerateBaseServing.beam_search does not reference the GR dispatcher"
    return None


def _validate_beam_render_admission() -> str | None:
    from vllm.entrypoints.generate.base.serving import GenerateBaseServing
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion

    for owner, name in (
        (GenerateBaseServing, "_preflight"),
        (OpenAIServingChat, "render_chat_request"),
        (OpenAIServingCompletion, "render_completion_request"),
    ):
        if not getattr(getattr(owner, name, None), _BEAM_PREFLIGHT_PATCH_MARKER, False):
            return f"{owner.__name__}.{name} does not reference the GR admission wrapper"
    return None


def validate_openai_beam_search_patch() -> str | None:
    """Verify every target mutated by the grouped OpenAI Beam installer."""

    from vllm_gr.entrypoints.openai.completion_batch_patch import (
        validate_completion_batch_patch,
    )

    failures = tuple(
        detail
        for detail in (
            _validate_beam_search_dispatch_patch(),
            _validate_beam_render_admission(),
            validate_completion_batch_patch(),
        )
        if detail is not None
    )
    return "; ".join(failures) or None
