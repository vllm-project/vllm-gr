# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""The upstream Beam name must never reach the retired GR frontend loop."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncGenerator, Callable
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from vllm_gr.entrypoints.openai.beam_search_patch import (
    beam_search_dispatch,
    patch_beam_search,
)


def _recorder(name: str, calls: list[tuple[str, dict[str, Any]]]) -> Callable[..., Any]:
    async def impl(self: object, **kwargs: Any) -> AsyncGenerator[str, None]:
        calls.append((name, kwargs))
        yield name

    return impl


def _dispatch(
    additional: dict[str, Any] | None,
    monkeypatch: Any,
    params: Any = "params",
    session_id: str | None = None,
    *,
    data_parallel_rank: int | None = None,
    trie_ids: list[int] | None = None,
    excluded_sids: list[Any] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    serving_engine = ModuleType("vllm_gr.entrypoints.openai.serving_engine")
    setattr(serving_engine, "beam_search", _recorder("v1", calls))
    monkeypatch.setitem(sys.modules, serving_engine.__name__, serving_engine)
    config = None if additional is None else SimpleNamespace(additional_config=additional)
    serving = SimpleNamespace(engine_client=SimpleNamespace(vllm_config=config))

    async def drain() -> None:
        outputs = [
            output
            async for output in beam_search_dispatch(
                serving,
                "prompt",
                "request-id",
                params,
                "lora",
                {"trace": "id"},
                session_id=session_id,
                data_parallel_rank=data_parallel_rank,
                trie_ids=trie_ids,
                excluded_sids=excluded_sids,
            )
        ]
        assert len(outputs) == 1

    asyncio.run(drain())
    return calls


@pytest.mark.parametrize("rank", [None, 0, 1])  # type: ignore[misc]
def test_v1_dispatch_preserves_upstream_arguments(monkeypatch: Any, rank: int | None) -> None:
    assert _dispatch(
        {"vllm_gr": {"gr": {"beam_width": [4] * 3, "candidate_width": [4] * 3}}},
        monkeypatch,
        data_parallel_rank=rank,
    ) == [
        (
            "v1",
            {
                "prompt": "prompt",
                "request_id": "request-id",
                "params": "params",
                "lora_request": "lora",
                "trace_headers": {"trace": "id"},
                "session_id": None,
                "priority": 0,
                "data_parallel_rank": rank,
            },
        )
    ]


def test_unconfigured_engine_rejects_beam(monkeypatch: Any) -> None:
    params = SimpleNamespace(beam_width=4, max_tokens=3)
    for additional in (None, {}, {"unrelated": True}):
        with pytest.raises(ValueError, match="gr.beam_width"):
            _dispatch(additional, monkeypatch, params)


@pytest.mark.parametrize("additional", [None, {}, {"unrelated": True}])  # type: ignore[misc]
def test_unconfigured_engine_rejects_explicit_per_parent_widths(
    additional: dict[str, Any] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = SimpleNamespace(beam_width=4, max_tokens=3, per_parent_beam_widths=[4, 2, 1])
    with pytest.raises(ValueError, match="gr.beam_width"):
        _dispatch(additional, monkeypatch, params)


def test_v1_dispatch_preserves_explicit_per_parent_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = SimpleNamespace(beam_width=4, max_tokens=3, per_parent_beam_widths=[4, 2, 1])
    calls = _dispatch(
        {"vllm_gr": {"gr": {"beam_width": [4] * 3, "candidate_width": [4] * 3}}},
        monkeypatch,
        params,
    )
    assert calls[0][0] == "v1"
    assert calls[0][1]["params"] is params


def test_dispatch_preserves_session_hint(monkeypatch: Any) -> None:
    for config in ({"vllm_gr": {"gr": {"beam_width": [4] * 3, "candidate_width": [4] * 3}}},):
        calls = _dispatch(config, monkeypatch, session_id="caller-session")
        assert calls[0][1]["session_id"] == "caller-session"


def test_trie_ids_are_forwarded_only_to_gr(monkeypatch: Any) -> None:
    calls = _dispatch(
        {"vllm_gr": {"gr": {"beam_width": [4] * 3, "candidate_width": [4] * 3}}},
        monkeypatch,
        trie_ids=[1, 0],
        excluded_sids=[[[1, 2, 3]]],
    )
    # Forwarded only when given: the upstream-arguments test sees neither key.
    assert calls[0][1]["trie_ids"] == [1, 0]
    assert calls[0][1]["excluded_sids"] == [[[1, 2, 3]]]
    with pytest.raises(ValueError, match="gr.beam_width"):
        _dispatch(None, monkeypatch, trie_ids=[1])


def test_fallback_records_running_out_is_a_clear_error(monkeypatch: Any) -> None:
    from vllm_gr.entrypoints.openai.beam_search_patch import _COMPLETION_PROMPTS

    config = {"vllm_gr": {"gr": {"beam_width": [4] * 3, "candidate_width": [4] * 3}}}
    token = _COMPLETION_PROMPTS.set(iter(()))
    try:
        with pytest.raises(RuntimeError, match="more Beam calls than prompts"):
            _dispatch(config, monkeypatch)
    finally:
        _COMPLETION_PROMPTS.reset(token)


def test_completion_fallback_binds_ids_before_iteration(monkeypatch: Any) -> None:
    from vllm_gr.entrypoints.openai import completion_batch_patch as completion
    from vllm_gr.entrypoints.openai import serving_engine
    from vllm_gr.entrypoints.openai.beam_search_patch import _COMPLETION_PROMPTS

    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(serving_engine, "beam_search", _recorder("v1", calls))
    serving = SimpleNamespace(
        engine_client=SimpleNamespace(
            vllm_config=SimpleNamespace(
                additional_config={
                    "vllm_gr": {"gr": {"beam_width": [4] * 3, "candidate_width": [4] * 3}}
                }
            )
        )
    )

    async def upstream(self: Any, request: Any, raw_request: Any) -> list[Any]:
        generators = []
        for i in range(3):
            await asyncio.sleep(0)  # Interleave two requests during splitting.
            generators.append(beam_search_dispatch(self, i, request.request_id, "params"))
        return generators

    monkeypatch.setattr(completion, "_original_create_completion", upstream)

    async def run() -> None:
        requests = [
            SimpleNamespace(request_id=name, prompt=["x"] * 3, vllm_xargs={"trie_ids": ids})
            for name, ids in (("a", [0, 1, 2]), ("b", [2, 0, 1]))
        ]
        exclusions = [[np.array([[n, 0, 0]], dtype=np.int32), None, None] for n in range(2)]
        batches = await asyncio.gather(
            *[
                completion._delegate_completion(serving, request, None, sids)
                for request, sids in zip(requests, exclusions)
            ]
        )
        assert _COMPLETION_PROMPTS.get() is None
        for generators in batches:
            for generator in reversed(generators):
                assert [output async for output in generator] == ["v1"]
        assert [
            output async for output in beam_search_dispatch(serving, "default", "c", "params")
        ] == ["v1"]

    asyncio.run(run())
    assert [
        (
            kwargs["request_id"],
            kwargs["prompt"],
            kwargs.get("trie_ids"),
            [sids.tolist() for sids in kwargs.get("excluded_sids") or ()],
        )
        for _, kwargs in calls
    ] == [
        ("a", 2, [2], []),
        ("a", 1, [1], []),
        ("a", 0, [0], [[[0, 0, 0]]]),
        ("b", 2, [1], []),
        ("b", 1, [0], []),
        ("b", 0, [2], [[[1, 0, 0]]]),
        ("c", "default", None, []),
    ]


def test_completion_schema_accepts_trie_id_list(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    from vllm_gr import patch as runtime_patch
    from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchRequestError
    from vllm_gr.entrypoints.openai.completion_batch_patch import (
        _excluded_sids_per_prompt,
    )
    from vllm_gr.entrypoints.openai.protocol import (
        refusing_chat_excluded_sids,
        to_beam_search_params,
    )

    sampling_patch = next(
        patch
        for patch in runtime_patch._required_beam_patches()
        if patch.name == "chat_sampling_conversion"
    )
    field = CompletionRequest.model_fields["vllm_xargs"]
    try:
        with monkeypatch.context() as changes:
            changes.setattr(runtime_patch, "_LAST_BEAM_PATCH_REPORT", None)
            changes.setattr(ChatCompletionRequest, "to_beam_search_params", to_beam_search_params)
            changes.setattr(CompletionRequest, "to_beam_search_params", to_beam_search_params)
            changes.setattr(
                ChatCompletionRequest,
                "to_sampling_params",
                refusing_chat_excluded_sids(ChatCompletionRequest.to_sampling_params),
            )
            changes.setattr(field, "annotation", dict[str, str | int | float] | None)
            CompletionRequest.model_rebuild(force=True)

            # Chat and Completion methods are live, but the Completion schema drifted.
            assert "CompletionRequest.vllm_xargs" in (sampling_patch.verify() or "")
            report = runtime_patch._initialize_beam_patch_plan((sampling_patch,))
            assert report.statuses() == {"chat_sampling_conversion": "applied"}
            request = CompletionRequest.model_validate(
                {
                    "model": "test",
                    "prompt": ["a", "b"],
                    "use_beam_search": True,
                    "vllm_xargs": {"trie_ids": [1, 0], "excluded_sids": [[[1, 2, 3]], []]},
                }
            )
            assert request.vllm_xargs["trie_ids"] == [1, 0]
            assert request.vllm_xargs["excluded_sids"] == [[[1, 2, 3]], []]
            flat = CompletionRequest.model_validate(
                {"model": "test", "prompt": "a", "vllm_xargs": {"excluded_sids": [[1, 2, 3]]}}
            )
            assert flat.vllm_xargs["excluded_sids"] == [[1, 2, 3]]
            # The schema leaves elements to the normalizer: null is "no list", and
            # a bad token gets one positional message instead of a union error.
            loose = CompletionRequest.model_validate(
                {
                    "model": "test",
                    "prompt": ["a", "b"],
                    "vllm_xargs": {"excluded_sids": [None, [[1, 2, "x"]]]},
                }
            )
            with pytest.raises(
                BeamSearchRequestError, match=r"^excluded_sids\[1\]\[0\] has a str token"
            ):
                _excluded_sids_per_prompt(loose, supported=True)

            # Drift at only the Completion method must also trigger repair.
            changes.setattr(CompletionRequest, "to_beam_search_params", lambda *args: None)
            assert "CompletionRequest.to_beam_search_params" in (sampling_patch.verify() or "")
            report = runtime_patch._initialize_beam_patch_plan((sampling_patch,))
            assert report.statuses() == {"chat_sampling_conversion": "applied"}
            assert CompletionRequest.to_beam_search_params is to_beam_search_params
            assert sampling_patch.verify() is None
    finally:
        CompletionRequest.model_rebuild(force=True)


def test_legacy_gr_configuration_is_rejected(monkeypatch: Any) -> None:
    for additional in (
        {"vllm_gr_beam_max_width": 128},
        {"vllm_gr_catalog_path": "/unused/catalog.json"},
    ):
        with pytest.raises(ValueError, match="Removed vLLM-GR configuration keys"):
            _dispatch(additional, monkeypatch)


def test_patch_is_idempotent_and_keeps_native_mixin(monkeypatch: Any) -> None:
    from vllm.entrypoints.generate.base.serving import GenerateBaseServing
    from vllm.entrypoints.generate.beam_search.online import BeamSearchOnlineMixin

    from vllm_gr.entrypoints.openai.beam_search_patch import (
        validate_openai_beam_search_patch,
    )

    native = BeamSearchOnlineMixin.beam_search
    patch_beam_search()
    patch_beam_search()
    assert GenerateBaseServing.beam_search is beam_search_dispatch
    assert BeamSearchOnlineMixin.beam_search is native
    assert validate_openai_beam_search_patch() is None
    with pytest.raises(ValueError, match="gr.beam_width"):
        _dispatch(None, monkeypatch)


pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
