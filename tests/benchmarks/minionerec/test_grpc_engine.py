# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# ruff: noqa: E402 -- Optional gRPC dependencies must be checked before imports.

import asyncio
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import yaml

grpc = pytest.importorskip("grpc", minversion="1.84.0", reason="install vllm-gr[grpc]")
pytest.importorskip("google.protobuf", minversion="7.35.1", reason="install vllm-gr[grpc]")
pytest.importorskip("smg_grpc_servicer", reason="install vllm-gr[grpc]")

from benchmarks.minionerec import run
from tests.benchmarks.minionerec.test_run import install_fakes, make_work
from tests.helpers.gr_config import publish_test_limits
from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2 as pb
from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2_grpc as rpc
from vllm_gr.entrypoints.grpc.serving import BeamVllmEngineServicer
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchOutput,
    BeamBatchParams,
    BeamBatchRequest,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class FakeCore:
    """Model side of vLLM-GR's own servicer: ``test_run.FakeEngine``'s beams for every prompt."""

    url: str
    errored = False
    model_config = SimpleNamespace(max_model_len=1024, get_vocab_size=lambda: 128)
    input_processor = SimpleNamespace(tokenizer=None)
    release_gr_session = abort_gr_session = AsyncMock()

    def __init__(self) -> None:
        self.vllm_config = SimpleNamespace(additional_config={})
        self.requests: list[BeamBatchRequest] = []
        self.beams_per_prompt = 50

    async def submit_gr_session(self, request: BeamBatchRequest) -> BeamBatchRequest:
        self.requests.append(request)
        return request

    async def wait_gr_session(self, session_id: str, request: BeamBatchRequest) -> BeamBatchResult:
        tails = ([(10, 11, 12)] + [(13, 14, 15)] * 49)[: self.beams_per_prompt]
        beams = tuple(
            BeamOutputSequence(tail, -float(i), (), "length", None) for i, tail in enumerate(tails)
        )
        items = (
            BeamRequestOutput(item.item_index, item.request.request_id, beams)
            for item in request.items
        )
        output = BeamBatchOutput(items=tuple(items))
        return BeamBatchResult(BEAM_BATCH_PROTOCOL_VERSION, session_id, output=output, failure=None)


@pytest.fixture  # type: ignore[misc]
def core() -> Iterator[FakeCore]:
    """A gRPC server on a free port; ``core.url`` is its address."""
    fake = FakeCore()
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever)
    thread.start()

    async def start() -> Any:
        server = grpc.aio.server()
        rpc.add_VllmEngineServicer_to_server(BeamVllmEngineServicer(fake, 0.0), server)
        fake.url = f"grpc://127.0.0.1:{server.add_insecure_port('127.0.0.1:0')}"
        await server.start()
        return server

    server = asyncio.run_coroutine_threadsafe(start(), loop).result(timeout=30)
    yield fake
    asyncio.run_coroutine_threadsafe(server.stop(None), loop).result(timeout=30)
    loop.call_soon_threadsafe(loop.stop)
    thread.join()
    loop.close()


def test_grpc_run_writes_the_local_run_records_and_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, core: FakeCore
) -> None:
    engine = install_fakes(monkeypatch)
    work = make_work(tmp_path, 5)
    digests = dict.fromkeys(("artifact", "tokenizer"), "sha256:" + "0" * 64)
    (work / "prepare.json").write_text(json.dumps({"category": "c", "digests": digests}))
    argv = ["--work", str(work), "--batch-size", "2", "--out-dir"]
    assert run.main([*argv, str(tmp_path), "--write-server-config"]) == 0
    settings = yaml.safe_load((tmp_path / "server.yaml").read_text())
    core.vllm_config.additional_config["vllm_gr"] = {"gr": settings["gr"]}
    publish_test_limits(core.vllm_config, "cuda")

    records, meta = {}, {}
    for name, flags in {"local": [], "grpc": ["--url", core.url]}.items():
        out = tmp_path / name
        assert run.main([*argv, str(out), *flags]) == 0
        records[name] = json.loads((out / "predictions.json").read_text())
        meta[name] = json.loads((out / "run_meta.json").read_text())
    assert len(engine.instances) == 1  # --url starts no local engine
    assert records["grpc"] == records["local"]
    assert records["grpc"][0]["scores"] == [-float(i) for i in range(50)]
    assert meta["grpc"]["url"] == core.url and meta["grpc"]["gpu"] is None
    assert "gRPC service has no" in meta["grpc"]["graph_replay"]["error"]

    prompts = [[1] * (i + 2) for i in range(5)]
    sent = [[list(i.request.prompt_token_ids) for i in r.items] for r in core.requests]
    assert sent == [prompts[:2], prompts[:2], prompts[2:4], prompts[4:]]  # warmup first
    for request in core.requests:
        assert request.beam_params == BeamBatchParams(
            beam_width=50, max_tokens=3, temperature=0.0, stop_token_ids=(),
            ignore_stop_tokens=True, constraint_resource_id="default", length_penalty=0.0,
            candidate_width=50)  # fmt: skip
        assert request.output_options.num_return_sequences == 50


@pytest.mark.parametrize("flags", [[], [True] * 49, [True] * 49 + [False]])  # type: ignore[misc]
def test_every_beam_needs_its_own_score_flag(flags: list[bool]) -> None:
    from benchmarks.minionerec.grpc_engine import GRPCEngine

    beams = pb.BeamBatchOutput(
        output_ids=range(150), output_offsets=range(0, 151, 3),
        cumulative_logprobs=[0.0] * 50, has_cumulative_logprob=flags,
    )  # fmt: skip
    reply = pb.BatchGenerateResponse(items=[pb.BatchGenerateItem(beams=beams)])
    with GRPCEngine("unused") as engine:
        engine.stub = SimpleNamespace(GenerateBatch=lambda request, timeout: reply)
        with pytest.raises(RuntimeError, match="each with a score"):
            engine.beam_search([{"prompt_token_ids": [1]}], run.beam_params(), "full")


def test_grpc_run_stops_on_a_refused_request_or_missing_beams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, core: FakeCore
) -> None:
    install_fakes(monkeypatch)
    out = tmp_path / "out"
    argv = ["--work", str(make_work(tmp_path, 1)), "--out-dir", str(out), "--url", core.url]
    publish_test_limits(core.vllm_config, "cuda")
    core.beams_per_prompt = 49
    with pytest.raises(RuntimeError, match="49 beams, expected 50"):
        run.main(argv)
    gr = {"beam_batch_sizes": [2]}
    core.vllm_config = SimpleNamespace(additional_config={"vllm_gr": {"gr": gr}})
    publish_test_limits(core.vllm_config, "cuda")
    with pytest.raises(grpc.RpcError, match="Beam batch size 1 is not in"):
        run.main(argv)
    assert not (out / "predictions.json").exists()


def test_server_config_gives_the_server_the_local_engine_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.entrypoints.cli.serve import GRServeSubcommand
    from vllm_gr.entrypoints.cli.serve_config import GRArgumentParser

    engine = install_fakes(monkeypatch)
    work = make_work(tmp_path, 5)
    (work / "model").mkdir()
    digests = dict.fromkeys(("artifact", "tokenizer"), "sha256:" + "0" * 64)
    (work / "prepare.json").write_text(json.dumps({"category": "c", "digests": digests}))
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
