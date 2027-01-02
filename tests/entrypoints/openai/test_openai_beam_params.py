# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise Beam extension parameters through the upstream HTTP routes."""

import asyncio
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import ValidationError
from vllm.entrypoints.openai.chat_completion.api_router import router as chat_router
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from vllm.entrypoints.openai.completion.api_router import router as completion_router
from vllm.entrypoints.openai.completion.protocol import (
    CompletionRequest,
    CompletionResponse,
)
from vllm.entrypoints.serve.engine import protocol as engine_protocol

from vllm_gr.entrypoints.openai.beam_search_patch import (
    patch_beam_render_admission,
    patch_sampling,
    validate_sampling_patch,
)
from vllm_gr.sampling_params import BeamSearchParams


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("owner_module", "owner_name", "method"),
    [
        ("vllm.entrypoints.generate.base.serving", "GenerateBaseServing", "_preflight"),
        (
            "vllm.entrypoints.openai.chat_completion.serving",
            "OpenAIServingChat",
            "render_chat_request",
        ),
        (
            "vllm.entrypoints.openai.completion.serving",
            "OpenAIServingCompletion",
            "render_completion_request",
        ),
    ],
)
def test_preflight_patch_detects_lost_binding(
    monkeypatch: pytest.MonkeyPatch, owner_module: str, owner_name: str, method: str
) -> None:
    from importlib import import_module

    from vllm_gr.entrypoints.openai.beam_search_patch import (
        _validate_beam_render_admission,
    )

    patch_beam_render_admission()
    assert _validate_beam_render_admission() is None
    owner = getattr(import_module(owner_module), owner_name)
    monkeypatch.setattr(owner, method, getattr(owner, method).__wrapped__)
    assert method in (_validate_beam_render_admission() or "")
    patch_beam_render_admission()
    assert _validate_beam_render_admission() is None


def test_gr_beam_preflight_counts_prompt_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.entrypoints.generate.base.serving import GenerateBaseServing
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion

    for cls, method in (
        (GenerateBaseServing, "_preflight"),
        (OpenAIServingChat, "render_chat_request"),
        (OpenAIServingCompletion, "render_completion_request"),
    ):
        monkeypatch.setattr(cls, method, getattr(cls, method))
    patch_beam_render_admission()
    patch_beam_render_admission()
    preflight_counts: list[int] = []

    async def check_model(request: Any) -> None:
        await asyncio.sleep(0)

    async def render(request: Any, *, skip_mm_cache: bool = False, tok_params: Any = None) -> Any:
        assert not skip_mm_cache and tok_params is None
        return request

    serving = SimpleNamespace(
        _check_model=check_model,
        online_renderer=SimpleNamespace(render_completion=render, render_chat=render),
        engine_client=SimpleNamespace(
            errored=False,
            check_admission=preflight_counts.append,
            vllm_config=SimpleNamespace(
                additional_config={
                    "vllm_gr": {"gr": {"beam_width": [128] * 3, "candidate_width": [128] * 3}},
                }
            ),
        ),
    )
    serving._preflight = lambda n: GenerateBaseServing._preflight(serving, n)
    completion = CompletionRequest(model="test", prompt=[[1], [2]], n=128, use_beam_search=True)
    chat = ChatCompletionRequest(
        model="test", messages=[{"role": "user", "content": "hello"}], n=128, use_beam_search=True
    )
    ordinary = CompletionRequest(model="test", prompt=[1], n=3)

    async def run() -> None:
        expected = [completion, chat, ordinary]
        actual = await asyncio.gather(
            OpenAIServingCompletion.render_completion_request(serving, completion),
            OpenAIServingChat.render_chat_request(serving, chat),
            OpenAIServingCompletion.render_completion_request(serving, ordinary),
        )
        assert all(a is e for a, e in zip(actual, expected, strict=True))

    asyncio.run(run())
    assert preflight_counts == [2, 1, 3]
    assert completion.n == chat.n == 128


@pytest.fixture  # type: ignore[misc]
def sampling_patch() -> Iterator[None]:
    field = CompletionRequest.model_fields["vllm_xargs"]
    original_annotation = field.annotation
    original_completion = CompletionRequest.to_beam_search_params
    original_chat = ChatCompletionRequest.to_beam_search_params
    original_chat_sampling = ChatCompletionRequest.to_sampling_params
    try:
        patch_sampling()
        patch_sampling()  # Startup patch installation is idempotent.
        yield
    finally:
        field.annotation = original_annotation
        CompletionRequest.model_rebuild(force=True)
        CompletionRequest.to_beam_search_params = original_completion
        ChatCompletionRequest.to_beam_search_params = original_chat
        ChatCompletionRequest.to_sampling_params = original_chat_sampling


@pytest.mark.parametrize("chat", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("explicit_k", [False, True])  # type: ignore[misc]
def test_http_beam_extension_parameters_reach_handler(
    sampling_patch: None, chat: bool, explicit_k: bool
) -> None:
    _exercise_http_beam_extension_parameters(chat, explicit_k)


def _exercise_http_beam_extension_parameters(chat: bool, explicit_k: bool) -> None:
    # These are the real upstream routers, imported before the patch is applied.
    # Only model serving is recorded; JSON validation and parameter conversion
    # use the production classes and functions.
    router = chat_router if chat else completion_router
    response_type = ChatCompletionResponse if chat else CompletionResponse
    received: list[tuple[dict[str, Any], BeamSearchParams]] = []

    async def handler(
        request: Any, raw_request: Request
    ) -> ChatCompletionResponse | CompletionResponse:
        params = request.to_beam_search_params(request.max_tokens, {})
        received.append((request.vllm_xargs, params))
        return response_type(
            id="test-response",
            created=0,
            model="test-model",
            choices=[],
            usage=engine_protocol.UsageInfo(),
        )

    app = FastAPI()
    app.state.openai_serving_chat = SimpleNamespace(create_chat_completion=handler)
    app.state.openai_serving_completion = SimpleNamespace(create_completion=handler)
    app.include_router(router)
    extra: dict[str, Any] = {
        "result_width": 1,
        "custom_tag": "legacy",
        "custom_count": 7,
        "custom_scale": 0.5,
    }
    if not chat:  # Only the Completion schema carries the GR list extensions.
        # null reads as no lists.
        extra["excluded_sids"] = [[[1, 2, 3], [4, 5, 6]]] if explicit_k else None
    if explicit_k:
        extra.update(dynamic_beam_widths=[4, 2, 1], per_parent_beam_widths=[4, 2, 1])
    payload: dict[str, Any] = {
        "model": "test-model",
        "n": 4,
        "max_tokens": 3,
        "use_beam_search": True,
        "ignore_eos": True,
        "vllm_xargs": extra,
    }
    if chat:
        payload["messages"] = [{"role": "user", "content": "hello"}]
    else:
        payload["prompt"] = "hello"
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions" if chat else "/v1/completions", json=payload)
    assert response.status_code == 200, response.text
    assert len(received) == 1
    extra_received, params = received[0]
    assert extra_received == extra
    assert params.result_width == 1
    assert params.dynamic_beam_widths == ([4, 2, 1] if explicit_k else None)
    assert params.per_parent_beam_widths == ([4, 2, 1] if explicit_k else None)


@pytest.mark.l1  # type: ignore[misc]
def test_completion_schema_describes_excluded_sids(sampling_patch: None) -> None:
    """Generated clients see one key that nests lists or takes null; the others keep their rule."""
    null, integer = {"type": "null"}, {"type": "integer"}
    token = {"type": "integer", "minimum": 0, "exclusiveMaximum": 2**31}
    sid = {"type": "array", "items": token, "minItems": 3, "maxItems": 3}
    prompt = {"type": "array", "items": sid, "maxItems": 4096}
    lists = {"type": "array", "items": {"anyOf": [prompt, null]}}
    others = [{"type": "string"}, integer, {"type": "number"}, {"type": "array", "items": integer}]
    assert CompletionRequest.model_json_schema()["properties"]["vllm_xargs"]["anyOf"] == [
        {
            "type": "object",
            "properties": {"excluded_sids": {"anyOf": [lists, null]}},
            "additionalProperties": {"anyOf": others},
        },
        null,
    ]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("value", [[[1, 2]], None, [1, "x"]])  # type: ignore[misc]
def test_completion_xargs_keep_upstream_values_except_excluded_sids(
    sampling_patch: None, value: Any
) -> None:
    """Only excluded_sids nests lists or takes null; other keys keep main's rule."""
    with pytest.raises(ValidationError, match="vllm_xargs.custom_key must be"):
        CompletionRequest.model_validate(
            {"model": "m", "prompt": "hello", "vllm_xargs": {"custom_key": value}}
        )
    xargs = {
        "excluded_sids": [[[1, 2, 3]], None],
        "trie_ids": [1, 0],
        "custom_tag": "x",
        "custom_scale": 0.5,
    }
    request = CompletionRequest.model_validate(
        {"model": "m", "prompt": "hello", "vllm_xargs": xargs}
    )
    assert request.vllm_xargs == xargs
    request = CompletionRequest.model_validate(
        {"model": "m", "prompt": "hello", "vllm_xargs": {"excluded_sids": None}}
    )
    assert request.vllm_xargs == {"excluded_sids": None}


@pytest.mark.l1  # type: ignore[misc]
def test_completion_xargs_name_excluded_sids_for_a_nested_near_miss(
    sampling_patch: None,
) -> None:
    """A nested list under a misspelled key is refused with the real key's name."""
    with pytest.raises(ValidationError, match="the key is 'excluded_sids'"):
        CompletionRequest.model_validate(
            {"model": "m", "prompt": "hello", "vllm_xargs": {"exclude_sids": [[[1, 2, 3]]]}}
        )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("beam", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "field", [{"vllm_xargs": {"excluded_sids": [1, 2, 3]}}, {"excluded_sids": [[1, 2, 3]]}]
)
def test_chat_refuses_excluded_sids(
    sampling_patch: None, beam: bool, field: dict[str, Any]
) -> None:
    """Chat cannot apply a list, in vllm_xargs or top level; refuse it rather than ignore it,
    with or without Beam."""
    from vllm.entrypoints.serve.exception_handling.register import (
        init_exception_handler,
    )

    async def handler(request: Any, raw_request: Request) -> None:
        # As upstream's Chat handler picks its parameters.
        if request.use_beam_search:
            request.to_beam_search_params(request.max_tokens, {})
        else:
            request.to_sampling_params(request.max_tokens, {})
        raise AssertionError("Chat accepted excluded_sids")

    app = FastAPI()
    app.state.args = SimpleNamespace(log_error_stack=False)
    app.state.openai_serving_chat = SimpleNamespace(create_chat_completion=handler)
    app.include_router(chat_router)
    init_exception_handler(app)
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "n": 4,
        "max_tokens": 3,
        "use_beam_search": beam,
        **field,
    }
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 400, response.text
    assert "completions only" in response.json()["error"]["message"]
    # Other Chat requests keep upstream's parameters, and the startup check sees the wrapper.
    plain = ChatCompletionRequest.model_validate(
        {key: value for key, value in payload.items() if key not in field}
    )
    assert plain.to_sampling_params(3, {}).max_tokens == 3
    assert validate_sampling_patch() is None
    ChatCompletionRequest.to_sampling_params = ChatCompletionRequest.to_sampling_params.__wrapped__
    assert "to_sampling_params" in (validate_sampling_patch() or "")


def test_chat_http_handles_replaced_usage_info(
    sampling_patch: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ascend replaces UsageInfo and rebuilds the Chat response after collection.
    replacement_usage_info = type("ReplacementUsageInfo", (engine_protocol.UsageInfo,), {})

    field = ChatCompletionResponse.model_fields["usage"]
    try:
        with monkeypatch.context() as patch:
            patch.setattr(engine_protocol, "UsageInfo", replacement_usage_info)
            patch.setitem(ChatCompletionResponse.__annotations__, "usage", replacement_usage_info)
            patch.setattr(field, "annotation", replacement_usage_info)
            ChatCompletionResponse.model_rebuild(force=True)
            for explicit_k in (False, True):
                _exercise_http_beam_extension_parameters(chat=True, explicit_k=explicit_k)
    finally:
        # Restore Pydantic's validator after monkeypatch has restored the field.
        ChatCompletionResponse.model_rebuild(force=True)


pytestmark = pytest.mark.cpu_test


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("rank", [False, True, 0.0, -1, 2])  # type: ignore[misc]
def test_direct_serving_rejects_invalid_dp_rank(rank: Any) -> None:
    from vllm.exceptions import VLLMValidationError

    from vllm_gr.entrypoints.openai.serving_engine import _resolve_data_parallel_rank

    parallel = SimpleNamespace(data_parallel_size=2)
    client = SimpleNamespace(vllm_config=SimpleNamespace(parallel_config=parallel))
    with pytest.raises(VLLMValidationError):
        asyncio.run(_resolve_data_parallel_rank(client, rank))
    assert asyncio.run(_resolve_data_parallel_rank(client, 0)) == 0


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("count", [False, True])  # type: ignore[misc]
def test_non_beam_anthropic_render_arguments(monkeypatch: pytest.MonkeyPatch, count: bool) -> None:
    from unittest.mock import AsyncMock, Mock

    from vllm.entrypoints.anthropic import serving
    from vllm.entrypoints.anthropic.api_router import router
    from vllm.entrypoints.anthropic.protocol import AnthropicMessagesResponse

    patch_beam_render_admission()
    chat = ChatCompletionRequest(model="test", messages=[{"role": "user", "content": "hello"}])
    params = object()
    monkeypatch.setattr(serving, "apply_max_tokenize_tokens", lambda *_: params)
    monkeypatch.setattr(ChatCompletionRequest, "build_tok_params", lambda *_: params)
    handler: Any = serving.AnthropicServingMessages.__new__(serving.AnthropicServingMessages)
    handler.disabled_thinking_effort_resolver = AsyncMock()
    handler._merge_inline_system = False
    handler.to_chat_completion_request = Mock(return_value=chat)
    handler.model_config = SimpleNamespace()
    handler.max_tokenize_tokens = 128
    handler._check_model = AsyncMock(return_value=None)
    handler._preflight = Mock()
    render = AsyncMock(return_value=([], [{"prompt_token_ids": [1, 2]}]))
    handler.online_renderer = SimpleNamespace(render_chat=render)

    async def complete(request: ChatCompletionRequest, raw_request: Request) -> Any:
        await handler.render_chat_request(request)
        return AnthropicMessagesResponse.model_construct(id="msg_test")

    handler.create_chat_completion = complete
    app = FastAPI()
    app.include_router(router)
    app.state.anthropic_serving_messages = handler
    payload: dict[str, Any] = {"model": "test", "messages": [{"role": "user", "content": "hello"}]}
    if not count:
        payload["max_tokens"] = 4
    with TestClient(app) as client:
        response = client.post(
            "/v1/messages/count_tokens" if count else "/v1/messages", json=payload
        )
    assert response.status_code == 200, response.text
    assert response.json()["input_tokens" if count else "id"] == (2 if count else "msg_test")
    render.assert_awaited_once_with(chat, tok_params=params if count else None, skip_mm_cache=count)
