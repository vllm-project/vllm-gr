# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# ruff: noqa: E402 -- Optional gRPC dependencies must be checked before imports.

import argparse
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("grpc", minversion="1.84.0", reason="install vllm-gr[grpc]")
pytest.importorskip("google.protobuf", minversion="7.35.1", reason="install vllm-gr[grpc]")
pytest.importorskip("smg_grpc_servicer", reason="install vllm-gr[grpc]")

from benchmarks.minionerec import upstream
from benchmarks.minionerec.prompts import prompt_ids
from examples.online_serving.demo import minionerec, record, server
from tests.benchmarks.minionerec.test_grpc_engine import FakeCore, core  # noqa: F401
from tests.examples.online_serving.demo import toy
from tests.helpers.gr_config import publish_test_limits

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def demo() -> server.Demo:
    model = toy.Model(argparse.Namespace(fruits=16))
    return server.Demo(model, {mode: toy.Backend(mode) for mode in ("table", "none")})


@pytest.fixture  # type: ignore[misc]
def url(demo: server.Demo) -> Iterator[str]:
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(server.Handler, demo=demo)) as http:
        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        yield f"http://127.0.0.1:{http.server_address[1]}"
        http.shutdown()
        thread.join()


def call(url: str, body: Any = None, kind: str = "application/json") -> tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, data, {"Content-Type": kind})
        ) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_a_model_is_chosen_by_name_and_brings_its_own_options() -> None:
    argv = ["--model", toy.__name__, "--fruits", "20", "--url", "grpc://127.0.0.1:1"]
    built, _ = server.build(argparse.ArgumentParser(add_help=False), argv)
    assert isinstance(built.model, toy.Model) and len(built.model.items) == 22
    assert list(built.backends) == ["table"]  # no --unconstrained-url, no second list
    assert server.load_model("minionerec") is minionerec.Model


def test_answers_name_items_by_position_and_leave_other_codes_as_text(demo: server.Demo) -> None:
    items = demo.model.items
    for mode in demo.backends:
        answer = demo.recommend([3, 4, 5], mode)
        beams, _ = demo.backends[mode].ask(answer["request"]["ids"], demo.model.params)
        codes = [items[c]["code"] if isinstance(c, int) else c for c in answer["candidates"]]
        assert codes == ["<{}><{}>".format(*beam) for beam in beams]
        assert any(isinstance(c, str) for c in answer["candidates"]) == (mode == "none")
    assert demo.position[items[16]["code"]] == 9  # a shared code: the first item stands for both


def test_only_the_latest_purchases_are_sent(demo: server.Demo) -> None:
    long, last = demo.recommend(list(range(10)), "table"), demo.recommend([6, 7, 8, 9], "table")
    assert long["request"] == last["request"] and long["candidates"] == last["candidates"]


def test_http_answers_and_refusals(url: str, demo: server.Demo) -> None:
    status, store = call(url + "/api/store")
    assert status == 200 and store == demo.describe() and store["modes"] == ["table", "none"]
    ask = url + "/api/recommend"
    assert call(ask, {"history": [1, 1], "mode": "table"}) == (200, demo.recommend([1, 1], "table"))
    refused: list[Any] = [
        {"history": [], "mode": "table"},
        {"history": [99], "mode": "table"},
        {"history": [-1], "mode": "table"},
        {"history": [True], "mode": "table"},
        {"history": ["1"], "mode": "table"},
        {"history": [1] * 101, "mode": "table"},
        {"history": [1], "mode": "other"},
        {"history": [1]},
        [],
    ]
    for body in refused:
        assert call(ask, body)[0] == 400, body
    assert call(ask, {"history": [1], "mode": "table"}, "text/plain")[0] == 415
    for path in ("/app.js", "/index.html", "/"):
        with urllib.request.urlopen(url + path) as page:
            assert page.read() == (server.PAGE / (path[1:] or "index.html")).read_bytes()
    for path in ("/server.py", "/../server.py"):
        with pytest.raises(urllib.error.HTTPError, match="404"):
            urllib.request.urlopen(url + path)


def test_backend_sends_the_models_beams_to_vllm_gr(core: FakeCore) -> None:  # noqa: F811
    publish_test_limits(core.vllm_config, "cuda")
    beams, sent = server.Backend(core.url).ask([1, 2, 3], minionerec.Model.params)
    assert len(beams) == 50 and beams[0] == [10, 11, 12]
    [request] = sent["request"]["requests"]
    assert request["tokenized"]["input_ids"] == [1, 2, 3]
    assert request["beam_search"]["beam_width"] == 50 and sent["ms"] > 0
    assert len(sent["reply"]["items"]) == 1


def test_a_server_that_is_gone_is_reported(url: str, demo: server.Demo) -> None:
    demo.backends["table"] = server.Backend("grpc://127.0.0.1:1")
    status, answer = call(url + "/api/recommend", {"history": [1], "mode": "table"})
    assert status == 502 and "did not answer" in answer["error"]


def test_a_recording_holds_the_live_answers(tmp_path: Path, demo: server.Demo) -> None:
    saved = json.loads(record.save(tmp_path, record.record(demo, 2, "a test")).read_text())
    assert saved.items() >= demo.describe().items()
    assert len(saved["answers"]) == 3 + 9 + (3 + 2 + 2) + (2 + 1 + 1)
    for key, answer in saved["answers"].items():
        for mode in demo.backends:
            now = demo.recommend([int(i) for i in key.split()], mode)
            assert answer[mode]["candidates"] == now["candidates"]
            assert answer["request"] == now["request"]


def test_a_recording_keeps_all_candidates_above_twenty_beams(tmp_path: Path) -> None:
    model = toy.Model(argparse.Namespace(fruits=32))
    model.params = server.BeamSearchParams(beam_width=30, max_tokens=2, temperature=0.0)
    wide = server.Demo(model, {"table": toy.Backend("table")})
    saved = json.loads(record.save(tmp_path, record.record(wide, 0, "a test")).read_text())
    candidates = saved["answers"]["3 4 5"]["table"]["candidates"]
    assert len(candidates) == 30 and candidates == wide.recommend([3, 4, 5], "table")["candidates"]


def test_a_new_recording_joins_the_others(tmp_path: Path) -> None:
    index = tmp_path / "index.json"
    index.write_text(json.dumps([{"name": "Video", "url": "story.mp4"}]))
    toy_store = {"name": "Toy", "store": "Fruit stand"}
    for recording in (toy_store, toy_store, toy_store | {"store": "Tool shed"}):
        record.save(tmp_path, recording)
    names = [entry["name"] for entry in json.loads(index.read_text())]
    assert names == ["Video", "Toy: Fruit stand", "Toy: Tool shed"]


def test_minionerec_uses_the_recipes_prompt_and_products(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    category = "Office_Products"
    info, tests = upstream.info_path(tmp_path, category), upstream.eval_csv_path(tmp_path, category)
    codes = [f"<a_{i}><b_{i}><c_{i}>" for i in range(5)]
    titles = ["Pens &amp; ink", "Tape", "Glue", "Paper", "Desk", "Tape, blue"]
    info.parent.mkdir(parents=True)
    rows = zip([*codes, codes[1]], titles, strict=True)
    info.write_text("".join(f"{code}\t{title}\t{code}\n" for code, title in rows))
    tests.parent.mkdir(parents=True)
    lines = f'{codes[2]},u,"{[codes[1]]}",x\n{codes[4]},u,"{[codes[1], codes[1], codes[0]]}",x\n'
    tests.write_text("item_sid,user_id,history_item_sid,title\n" + lines)
    monkeypatch.setitem(minionerec.EXAMPLES, category, (1,))
    (tmp_path / "prepare.json").write_text(json.dumps({"category": category}))
    tokenizer = SimpleNamespace(
        bos_token_id=None,
        eos_token_id=0,
        encode=lambda text: [ord(c) for c in text],
        decode=lambda ids: "".join(map(chr, ids)),
        convert_ids_to_tokens=lambda ids: [chr(i) for i in ids],
    )
    monkeypatch.setattr(minionerec.AutoTokenizer, "from_pretrained", lambda _: tokenizer)
    model = minionerec.Model(argparse.Namespace(work=tmp_path, minionerec_dir=tmp_path))

    assert model.store == "Office Products" and model.items[0]["title"] == "Pens & ink"
    assert model.examples == [{"history": [1, 1, 0], "next": 4}]
    assert model.shelf == [1, 0]  # one common product for each first-level code
    text, ids = model.prompt(codes[:2])
    assert ids == prompt_ids(tokenizer, codes[:2]) and tokenizer.decode(ids) == text
    assert model.read([[*b"xyz"], [*b"abc"]]) == ["xyz", "abc"]
