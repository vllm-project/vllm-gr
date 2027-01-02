# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from vllm.entrypoints.openai.completion.api_router import router as completion_router
from vllm.entrypoints.openai.completion.protocol import (
    CompletionRequest,
    CompletionResponse,
)
from vllm.entrypoints.serve.dev.rpc.api_router import router as rpc_router

from benchmarks.minionerec import run
from tests.benchmarks.minionerec.test_run import install_fakes, make_work
from vllm_gr.entrypoints.openai.protocol import to_beam_search_params

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class FakeServing:
    """Model side of vLLM's own routes: ``test_run.FakeEngine``'s beams for every prompt."""

    def __init__(self) -> None:
        self.requests: list[CompletionRequest] = []
        self.beams_per_prompt = 50
        self.indexes = list(range(100))

    async def create_completion(
        self, request: CompletionRequest, raw_request: Request
    ) -> CompletionResponse:
        self.requests.append(request)
        tails = ([[10, 11, 12]] + [[13, 14, 15]] * 49)[: self.beams_per_prompt]
        beams = [(prompt, tail) for prompt in request.prompt for tail in tails]
        choices = [
            {"index": self.indexes[i], "text": "", "prompt_token_ids": prompt, "token_ids": tail}
            for i, (prompt, tail) in enumerate(beams)
        ]
        usage = {"prompt_tokens": 0, "total_tokens": 0}
        return CompletionResponse(model=request.model, choices=choices, usage=usage)

    async def collective_rpc(self, method: str, **_: Any) -> list[dict[str, Any]]:
        assert method == run.GRAPH_STATS_RPC
        return [{"runner": "Fake", "full_dispatches": len(self.requests)}]


@pytest.fixture  # type: ignore[misc]
def serving(monkeypatch: pytest.MonkeyPatch) -> FakeServing:
    fake = FakeServing()
    app = FastAPI()
    app.state.openai_serving_completion = app.state.engine_client = fake
    app.include_router(completion_router)
    app.include_router(rpc_router)
    monkeypatch.setattr("requests.Session", lambda: TestClient(app))
    return fake


def test_url_run_writes_the_local_run_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, serving: FakeServing
) -> None:
    engine = install_fakes(monkeypatch)
    work = make_work(tmp_path, 5)
    records, meta = {}, {}
    for name, flags in {"local": [], "http": ["--url", "http://server:8000/"]}.items():
        out = tmp_path / name
        argv = ["--work", str(work), "--out-dir", str(out), "--batch-size", "2", *flags]
        assert run.main(argv) == 0
        records[name] = json.loads((out / "predictions.json").read_text())
        meta[name] = json.loads((out / "run_meta.json").read_text())
    assert len(engine.instances) == 1  # --url starts no local engine
    for record in records["local"]:
        del record["scores"]  # not served over HTTP
    assert records["http"] == records["local"]
    assert meta["http"]["url"] == "http://server:8000/" and meta["local"]["url"] is None
    assert meta["http"]["gpu"] is None and meta["local"]["gpu"]
    assert meta["http"]["graph_replay"]["dispatch_deltas"] == {"full_dispatches": 3}

    salts = [request.cache_salt for request in serving.requests]
    assert salts == ["warmup0", "row0", "row2", "row4"]
    for request in serving.requests:
        assert request.model == str(work / "model")
        assert to_beam_search_params(request, request.max_tokens, {}) == run.beam_params()


def test_url_run_stops_on_a_refused_request_or_missing_beams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, serving: FakeServing
) -> None:
    install_fakes(monkeypatch)
    argv = ["--work", str(make_work(tmp_path, 1)), "--out-dir", str(tmp_path / "out")]
    serving.beams_per_prompt = 49
    with pytest.raises(RuntimeError, match="49 beams for 1 prompts of 50"):
        run.main([*argv, "--url", "http://server:8000"])
    with pytest.raises(RuntimeError, match="/v1/completions: HTTP 404"):
        run.main([*argv, "--url", "http://server:8000/wrong"])
    assert not (tmp_path / "out" / "predictions.json").exists()


@pytest.mark.parametrize("indexes", [[1, 0], [0, 0]], ids=["swapped", "repeated"])  # type: ignore[misc]
def test_url_run_stops_when_the_beams_are_out_of_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, serving: FakeServing, indexes: list[int]
) -> None:
    install_fakes(monkeypatch)
    serving.indexes[:2] = indexes
    argv = ["--work", str(make_work(tmp_path, 1)), "--out-dir", str(tmp_path / "out")]
    with pytest.raises(RuntimeError, match=r"choice \d has index"):
        run.main([*argv, "--url", "http://server:8000"])
    assert not (tmp_path / "out" / "predictions.json").exists()


def test_server_config_gives_the_server_the_local_engine_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.entrypoints.cli.serve import GRServeSubcommand
    from vllm_gr.entrypoints.cli.serve_config import GRArgumentParser

    engine = install_fakes(monkeypatch)
    work = make_work(tmp_path, 5)
    argv = ["--work", str(work), "--out-dir", str(tmp_path)]
    assert run.main([*argv, "--write-server-config"]) == 0
    assert not engine.instances
    run.main(argv)
    (local,) = engine.instances

    parser = GRArgumentParser()
    serve = GRServeSubcommand()
    serve.subparser_init(parser.add_subparsers(dest="subparser"))
    args = parser.parse_args(["serve", "--config", str(tmp_path / "server.yaml")])
    serve.validate(args)
    settings = vars(args)
    assert settings["gr"] == [local.kwargs.pop("gr")]
    assert {name: settings[name] for name in local.kwargs} == local.kwargs
    serve.prepare_args(args)  # vLLM-GR's own validation of the ``gr`` block
