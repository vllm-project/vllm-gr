# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Serve the demo page and send its questions to running ``vllm serve --gr --grpc`` servers.

A browser cannot call gRPC, and a prompt comes from the model's own Python code, so this small
server sits in between. It knows nothing about the model: see ``recommender.py``.

    python -m examples.online_serving.demo.server --model minionerec --work W \\
        --minionerec-dir M --url grpc://127.0.0.1:50051 [--unconstrained-url grpc://...]
"""

import argparse
import importlib
import json
import threading
import time
from collections.abc import Sequence
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from typing import Any

import grpc
from google.protobuf.json_format import MessageToDict

from examples.online_serving.demo.recommender import Recommender
from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2 as pb
from vllm_gr.entrypoints.grpc.generated.vllm_engine_pb2_grpc import VllmEngineStub
from vllm_gr.sampling_params import BeamSearchParams

PAGE = Path(__file__).with_name("page")
MAX_PICKS = 100


class Backend:
    """One vLLM-GR server. The only place that knows how it is called."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.stub = VllmEngineStub(grpc.insecure_channel(url.removeprefix("grpc://")))
        self.lock = threading.Lock()  # the engine runs one Beam request at a time

    def ask(
        self, ids: list[int], params: BeamSearchParams
    ) -> tuple[list[list[int]], dict[str, Any]]:
        """The generated tokens of each beam in the engine's order, which is best first, and the
        request and reply exactly as they were sent.
        """
        request = pb.GenerateRequest(
            tokenized=pb.TokenizedInput(input_ids=ids),
            sampling_params=pb.SamplingParams(
                max_tokens=params.max_tokens,
                temperature=params.temperature,
                ignore_eos=params.ignore_eos,
            ),
            beam_search=pb.BeamSearchOptions(
                beam_width=params.beam_width, length_penalty=params.length_penalty
            ),
        )
        batch = pb.BatchGenerateRequest(requests=[request])
        with self.lock:
            start = time.perf_counter()
            reply = self.stub.GenerateBatch(batch, timeout=600)
            ms = (time.perf_counter() - start) * 1000

        [item] = reply.items
        tokens = list(item.beams.output_ids)
        beams = [tokens[start:end] for start, end in pairwise(item.beams.output_offsets)]
        return beams, {
            "ms": round(ms, 1),
            "rpc": f"{self.url} GenerateBatch",
            "request": MessageToDict(batch, preserving_proto_field_name=True),
            "reply": MessageToDict(reply, preserving_proto_field_name=True),
        }


class Demo:
    def __init__(self, model: Recommender, backends: dict[str, Backend]) -> None:
        self.model, self.backends = model, backends
        self.position: dict[str, int] = {}  # items can share a code: the first stands for all
        for i, item in enumerate(model.items):
            self.position.setdefault(item["code"], i)

    def describe(self) -> dict[str, Any]:
        """All that the page knows about the model."""
        m = self.model
        return {
            "name": m.name,
            "store": m.store,
            "note": m.note,
            "rule_note": m.rule_note,
            "credit": m.credit,
            "max_history": m.max_history,
            "items": m.items,
            "shelf": [i for i in m.shelf if i < len(m.items)],
            "examples": list(m.examples),
            "examples_note": m.examples_note,
            "modes": list(self.backends),
        }

    def recommend(self, history: Any, mode: Any) -> dict[str, Any]:
        """``candidates``, best first: an item's position, or the text of a code no item has."""
        if mode not in self.backends:
            raise ValueError(f"mode must be one of {list(self.backends)}")
        if not isinstance(history, list) or not 1 <= len(history) <= MAX_PICKS:
            raise ValueError(f"history must hold 1 to {MAX_PICKS} products")
        if not all(type(i) is int and 0 <= i < len(self.model.items) for i in history):
            raise ValueError("history must hold positions in items")
        codes = [self.model.items[i]["code"] for i in history][-self.model.max_history :]
        text, ids = self.model.prompt(codes)
        beams, sent = self.backends[mode].ask(ids, self.model.params)
        codes = self.model.read(beams)
        return {"candidates": [self.position.get(c, c) for c in codes], "prompt": text, **sent}


class Handler(SimpleHTTPRequestHandler):
    """The files in ``page/``, and the two addresses that the page asks for its data."""

    def __init__(self, *args: Any, demo: Demo) -> None:
        self.demo = demo
        super().__init__(*args, directory=str(PAGE))

    def _json(self, status: int, value: Any) -> None:
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/store":
            self._json(200, self.demo.describe())
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/api/recommend":
            return self._json(404, {"error": "not found"})
        # Another site's page can send a form here, but not JSON.
        if self.headers.get_content_type() != "application/json":
            return self._json(415, {"error": "send application/json"})
        try:
            body = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 10_000)))
            answer = self.demo.recommend(body["history"], body["mode"])
        except grpc.RpcError as exc:
            return self._json(502, {"error": f"vLLM-GR did not answer: {exc.details()}"})
        except (ValueError, TypeError, KeyError) as exc:
            return self._json(400, {"error": f"bad request: {exc}"})
        self._json(200, answer)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def load_model(name: str) -> type[Recommender]:
    """The ``Model`` class of a file next to this one, or of any module by its dotted name."""
    module = importlib.import_module(name if "." in name else f"{__package__}.{name}")
    return module.Model


def build(
    p: argparse.ArgumentParser, argv: Sequence[str] | None = None
) -> tuple[Demo, argparse.Namespace]:
    """Add the options of the demo and of the chosen model to ``p`` (made with
    ``add_help=False``), and load what they name.
    """
    p.add_argument("--model", default="minionerec", help="a file here, or a dotted module name")
    model = load_model(p.parse_known_args(argv)[0].model)
    p.add_argument("--help", action="help")
    p.add_argument("--url", required=True, help="vLLM-GR server with the table, grpc://HOST:PORT")
    p.add_argument("--unconstrained-url", help="a second server, run with --constraint-mode none")
    model.add_arguments(p.add_argument_group(f"{model.name} options"))
    args = p.parse_args(argv)
    urls = {"table": args.url, "none": args.unconstrained_url}
    backends = {mode: Backend(url) for mode, url in urls.items() if url}
    return Demo(model(args), backends), args


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], add_help=False)
    parser.add_argument("--host", default="127.0.0.1", help="the page has no login: keep it local")
    parser.add_argument("--port", type=int, default=8800)
    demo, args = build(parser, argv)
    with ThreadingHTTPServer((args.host, args.port), partial(Handler, demo=demo)) as server:
        print(f"open http://{args.host}:{server.server_address[1]}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
