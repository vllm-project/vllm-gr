# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import asyncio
import sys
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from runpy import run_path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class _Engine:
    def __init__(self, graphs: bool):
        self.graphs = graphs
        self.decode: Counter[str] = Counter()
        self.prefill: Counter[str] = Counter()
        self.seen: set[int] = set()
        self.events: list[list[Any]] = []
        self.geometry: dict[str, dict[str, int]] = {}
        self.generation = 0
        self.fallback: Counter[str] = Counter()
        self.paged_decode = True
        self.output_processor = SimpleNamespace(
            request_states={}, external_req_ids={}, has_unfinished_requests=lambda: False
        )

    def graph(self) -> dict[str, Any]:
        if not self.graphs:
            return {"captured": {}, "fallback": {}}
        return {
            "captured": {"17": [1, 2]},
            "captures": 2,
            "evictions": 0,
            "replayed": dict(self.decode),
            "fallback": {},
            "prefill": {
                "captured": [[17, 1 if key == "17:1:cached" else 17] for key in self.prefill],
                "captures": len(self.prefill),
                "evictions": 0,
                "replayed": dict(self.prefill),
                "replays": self.prefill.total(),
                "fallback": dict(self.fallback),
            },
        }

    def request(
        self,
        prompt: dict[str, list[int]],
        *,
        second_step: bool = True,
        prefill_fallback: bool = False,
    ) -> dict[str, int]:
        first_token = prompt["prompt_token_ids"][0]
        cached = first_token in self.seen
        self.seen.add(first_token)
        if prefill_fallback:
            self.fallback["changed_metadata"] += 1
        else:
            self.prefill["17:1:cached" if cached else "17:17:cold"] += 1
        self.decode["17:1"] += 1
        if second_step:
            self.decode["17:2"] += 1
        return {"scheduled_tokens": 1 if cached else 17, "cached_tokens": 16 if cached else 0}

    async def collective_rpc(self, name: str) -> Any:
        if name == "lifecycle_probe_begin":
            return ()
        assert name == "lifecycle_probe_trace"
        trace = {
            "events": self.events,
            "prefill": self.geometry,
            "owner_released": True,
            "native_requests": [],
            "pending_sample": False,
            "paged_decode": self.paged_decode,
            "graph": self.graph(),
        }
        self.events, self.geometry = [], {}
        self.paged_decode = True
        return (trace,)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("failure", "message"),
    [
        (None, ""),
        ("active-order", "active_cancel"),
        ("primary-warm-order", "primary prompt cache hit"),
        ("primary-warm-score", "primary prompt cache hit"),
        ("primary-warm-within-bf16", ""),
        ("normal-uses-cache", "primary prompt cache hit cold prefill"),
        ("alternate-uses-cache", "alternate prompt cache hit cold prefill"),
        ("eager-uses-cache", "eager alternate prompt cache hit cold prefill"),
        ("primary-warm-no-cache", "primary prompt cache hit warm prefill"),
        ("stale-prefill", "after_stale"),
        ("stale-mode", "after_stale"),
        ("stale-order", "after_stale"),
        ("stale-score", "after_stale"),
        ("alternate-cached-original", "alternate prompt cache hit"),
        ("alternate-cache-within-bf16", ""),
        ("compaction-both", "eager top-2"),
        ("admission-d2", "bad_width"),
        ("concurrent-fallback", "changed_metadata"),
    ],
)
def test_mocked_lifecycle_run_checks_runtime_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None, message: str
) -> None:
    legal = {(1, 2, 3)} if failure is None else {(1, 2, 3), (4, 5, 6)}
    paths = [(70, *path, 71) for path in sorted(legal)]
    tokenizer = SimpleNamespace(encode=lambda _: [2] * 16, convert_tokens_to_ids=lambda _: [70, 71])
    probe_profile = SimpleNamespace(boundary_tokens={"begin_token": "begin"}, catalog_source="host")
    catalog = (legal, tmp_path / "catalog", "artifact", "tokenizer")

    @asynccontextmanager
    async def build(args: Any) -> Any:
        yield _Engine(args.additional_config["vllm_gr"]["prefill_graph_enabled"])

    native_modules: dict[str, dict[str, object]] = {
        "probe_gr_beam": {
            "BLOCK_SIZE": 16,
            "PUBLIC_VIDEO_SIDS": [("a", "b", "c")] * 2,
            "SCORE_TOLERANCE": {"onerec": 0.2},
            "SID_BEGIN": "begin",
            "SID_END": "end",
            "WIDTH": 4,
            "ProbeProfile": lambda **_: probe_profile,
            "beam_profile": lambda *_, prefill_graph, **__: {
                "prefill_graph_enabled": prefill_graph
            },
            "engine_options": lambda _: {},
            "fixture": lambda *args: catalog,
            "fixture_prompts": lambda *args: (None, [1] * 16),
        },
        "transformers": {
            "AutoTokenizer": SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)
        },
        "vllm.engine.arg_utils": {"AsyncEngineArgs": SimpleNamespace},
        "vllm.entrypoints.generate.base.serving": {"GenerateBaseServing": object},
        "vllm.entrypoints.openai.api_server": {"build_async_engine_client_from_engine_args": build},
        "vllm.entrypoints.openai.models.serving": {
            "BaseModelPath": object,
            "OpenAIServingModels": object,
        },
        "vllm.inputs": {"tokens_input": lambda ids: {"prompt_token_ids": ids}},
        "vllm.v1.engine.exceptions": {"EngineDeadError": RuntimeError},
        "vllm_gr.config.parser": {
            "gr_config_to_mapping": dict,
            "load_gr_config": lambda overrides: overrides,
        },
        "vllm_gr.entrypoints.beam_search.exceptions": {"BeamSearchEngineError": RuntimeError},
        "vllm_gr.entrypoints.beam_search.input_processor": {"BeamSearchInputProcessor": object},
        "vllm_gr.entrypoints.beam_search.protocol": {"OnlineBeamSearchRequest": object},
        "vllm_gr.entrypoints.gr": {"GRLLM": object},
        "vllm_gr.plugin": {"initialize_runtime": lambda: None},
        "vllm_gr.sampling_params": {
            "BeamSearchParams": lambda **kw: SimpleNamespace(result_width=None, **kw)
        },
        "vllm_gr.v1.beam.batch_contracts": {
            "ADMISSION_REJECTED_CODE": "rejected",
            "materialize_beam_result": object,
        },
        "vllm_gr.v1.beam.dispatch": {
            "GR_RETIRE_RESULT_ATTR": "retire",
            "GR_WORKER_RESULT_ATTR": "result",
        },
    }
    for name, attrs in native_modules.items():
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    tools = REPO_ROOT / "tools/mlu"
    monkeypatch.syspath_prepend(str(tools))
    run = run_path(str(tools / "probe_gr_beam_lifecycle.py"))["run"]

    def serve(engine: _Engine, *_: Any) -> Any:
        async def stream(prompt: dict[str, list[int]], label: str, params: Any) -> Any:
            session = f"{label}-session"
            first_token = prompt["prompt_token_ids"][0]
            false_cold_hits = {
                "normal-uses-cache": "normal",
                "alternate-uses-cache": "different_prompt_replay",
                "eager-uses-cache": "different_prompt_eager",
            }
            if failure is not None and false_cold_hits.get(failure) == label:
                engine.seen.add(first_token)
            if failure == "primary-warm-no-cache" and label == "warm_control":
                engine.seen.discard(first_token)
            if failure == "stale-prefill" and label == "after_stale":
                engine.seen.discard(first_token)
            if failure == "stale-mode" and label == "after_stale":
                engine.paged_decode = False
            engine.geometry[session] = engine.request(
                prompt,
                prefill_fallback=failure == "concurrent-fallback"
                and label.startswith("concurrent_"),
            )
            for stage in range(3):
                for kind in ("execute", "sample"):
                    engine.events.append([kind, session, engine.generation, stage])
            engine.events.append(["retire", session, engine.generation])
            engine.generation += 1
            ranked = paths[: params.result_width]
            if failure == "active-order" and label == "after_active_cancel":
                ranked.reverse()
            follows_stale = label in {"after_stale", "concurrent_original"}
            if failure == "stale-order" and follows_stale:
                ranked.reverse()
            cached = bool(engine.geometry[session]["cached_tokens"])
            primary_warm = first_token == 1 and cached
            if failure == "primary-warm-order" and primary_warm:
                ranked.reverse()
            if failure == "alternate-cached-original" and first_token == 2:
                if cached:
                    first_token = 1
                else:
                    ranked.reverse()
            offset: float = first_token + (
                100 if failure == "compaction-both" and params.result_width == 2 else 0
            )
            if primary_warm and failure == "primary-warm-score":
                offset += 20
            if primary_warm and failure == "primary-warm-within-bf16":
                offset += 0.125
            if failure == "stale-score" and follows_stale:
                offset += 20
            if failure == "alternate-cache-within-bf16" and first_token == 2 and cached:
                offset += 0.125
            outputs = [
                SimpleNamespace(
                    token_ids=path, cumulative_logprob=-offset - index, finish_reason="length"
                )
                for index, path in enumerate(ranked)
            ]
            yield SimpleNamespace(finished=True, request_id=label, outputs=outputs)

        return SimpleNamespace(engine_client=engine, beam_search=stream)

    async def cancel(serving: Any, prompt: Any, *_: Any, waiting: bool, gate_stage: int) -> Any:
        engine = serving.engine_client
        if not waiting:
            assert gate_stage == 1
            engine.request(prompt, second_step=False)
        return {"case": "queued_cancel" if waiting else "active_cancel", "graph": engine.graph()}

    async def admit(serving: Any, prompt: Any, *_: Any) -> Any:
        engine = serving.engine_client
        engine.request(prompt, second_step=failure != "admission-d2")
        return [{"case": "bad_width", "graph": engine.graph()}]

    async def stale(serving: Any, prompt: Any, *_: Any) -> Any:
        engine = serving.engine_client
        engine.request(prompt, second_step=False)
        return {"graph": engine.graph()}

    def replace_fields(value: Any, **changes: Any) -> Any:
        return SimpleNamespace(**{**vars(value), **changes})

    run.__globals__.update(
        _serving=serve,
        _cancel=cancel,
        _direct_admission=admit,
        _stale_receipt=stale,
        _processes=lambda _: (),
        _stopped=lambda *args, **kwargs: {},
        replace=replace_fields,
        replace_struct=replace_fields,
    )

    def exercise() -> Any:
        graphs = failure not in {"normal-uses-cache", "alternate-uses-cache"}
        return asyncio.run(
            run(
                tmp_path,
                tmp_path,
                case="lifecycle",
                decode_graph=graphs,
                prefill_graph=graphs,
                paged_decode=True,
                profile_name="onerec",
            )
        )

    if message:
        with pytest.raises(AssertionError, match=message):
            exercise()
    else:
        report = exercise()
        assert report["status"] == "passed"
        primary_delta = 0.125 if failure == "primary-warm-within-bf16" else 0.0
        assert report["warm_control"]["cold_score_max_abs_error"] == primary_delta
        assert report["active_cancel"]["recovery"]["warm_score_max_abs_error"] == 0.0
        assert report["after_stale_receipt"]["warm_score_max_abs_error"] == 0.0
        replay = report["different_prompt_replay"]
        expected_delta = 0.125 if failure == "alternate-cache-within-bf16" else 0.0
        assert replay["warm"]["cold_score_max_abs_error"] == expected_delta
        assert replay["warm"]["eager_cold_score_max_abs_error"] == expected_delta
        assert replay["compacted"][2]["paths"] == paths
