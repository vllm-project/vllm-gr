# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-side tests for the paced Beam HTTP client."""

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from benchmarks.qwen.measure_serving import (
    measure,
    parse_args,
    prompts_for,
    summarize,
    validate_response,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

_ARGS = ["--model", "qwen", "--beam-width", "2", "--rates", "10000", "--output", "out.json"]


def _result(prompt: list[int]) -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": i,
                "prompt_token_ids": prompt,
                "token_ids": [i, 1, 2],
                "finish_reason": "length",
            }
            for i in range(2)
        ],
        "usage": {"prompt_tokens": len(prompt), "completion_tokens": 6},
    }


@pytest.mark.parametrize("length", [100, 128, 200])  # type: ignore[misc]
def test_prompt_replay(tmp_path: Path, length: int) -> None:
    args = parse_args([*_ARGS, "--requests", "2", "--context-len", str(length)])
    prompts = prompts_for(args)
    assert prompts == prompts_for(args)
    assert prompts[0] != prompts[1]
    assert all(len(prompt) == length for prompt in prompts)
    args.workload_jsonl = tmp_path / "prompts.jsonl"
    args.workload_jsonl.write_text(
        "".join(json.dumps({"input_ids": ids}) + "\n" for ids in prompts), encoding="utf-8"
    )
    assert prompts_for(args) == prompts
    args.context_len += 1
    with pytest.raises(ValueError, match="length"):
        prompts_for(args)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("field", "value"),
    [
        ("finish_reason", "stop"),
        ("index", 1),
        ("prompt_token_ids", [2]),
        ("token_ids", [True, 1, 2]),
    ],
)
def test_malformed_choice(field: str, value: Any) -> None:
    body = _result([1])
    body["choices"][0][field] = value
    with pytest.raises(ValueError):
        validate_response(body, [1], 2, 3)


def test_stability_and_latency_use_measured_samples() -> None:
    samples: list[dict[str, Any]] = [
        {"queue_ms": 1, "latency_ms": 55, "error": None} for _ in range(100)
    ]
    stable = summarize(samples, 50, 2.05)
    assert stable["successful_qps"] == pytest.approx(100 / 2.05)
    assert stable["p99_le_55ms"] is True
    assert summarize(samples[:10], 50, 0.2)["p99_le_55ms"] is None
    assert summarize(samples, 50, 3)["p99_le_55ms"] is None
    for sample in samples[-25:]:
        sample["latency_ms"] = 60
    assert summarize(samples, 50, 2.05)["p99_le_55ms"] is False
    for sample in samples[-25:]:
        sample["queue_ms"] = 25
    assert not summarize(samples, 50, 2.05)["stable"]


def test_local_completions_queue_errors_and_warmup() -> None:
    async def scenario() -> None:
        requests: list[dict[str, Any]] = []

        async def complete(request: web.Request) -> web.Response:
            data = await request.json()
            requests.append(data)
            await asyncio.sleep(0.01)
            if len(requests) == 4:
                return web.Response(status=503)
            result = _result(data["prompt"])
            if len(requests) == 5:
                result["choices"].pop()
            return web.json_response(result)

        app = web.Application()
        app.router.add_post("/v1/completions", complete)
        server = web.AppRunner(app)
        await server.setup()
        try:
            await web.TCPSite(server, "127.0.0.1", 0).start()
            args = parse_args([*_ARGS, "--requests", "3", "--warmup", "1"])
            args.base_url = f"http://127.0.0.1:{server.addresses[0][1]}"
            prompts = prompts_for(args)
            report = await measure(args, prompts)
        finally:
            await server.cleanup()
        assert len(requests) == 5
        assert all(r["return_token_ids"] and r["use_beam_search"] for r in requests)
        assert [r["prompt"] for r in requests[2:]] == prompts
        assert (
            report["input_sha256"]
            == hashlib.sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()
        )
        assert report["first_request"]["error"] is None and len(report["warmup"]) == 1
        (run,) = report["runs"]
        assert run["successes"] == 1 and run["error_rate"] == 2 / 3
        assert run["samples"][1]["error"] == "HTTP 503"
        assert run["samples"][2]["error"] == "unexpected beam count"
        assert run["samples"][2]["queue_ms"] >= 10
        assert run["samples"][2]["latency_ms"] > run["samples"][2]["queue_ms"]
        assert run["latency_ms"]["p99"] == run["samples"][0]["latency_ms"]
        assert report["best_stable_qps_at_55ms"] is None

    asyncio.run(scenario())
