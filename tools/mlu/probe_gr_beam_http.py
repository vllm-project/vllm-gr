# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Verify installed GR Beam HTTP against the offline MLU report."""

import argparse
import json
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from probe_gr_beam import (
    DEFAULT_PROFILE,
    WIDTH,
    add_profile_arguments,
    beam_profile,
    engine_options,
    fixture,
    resolve_profile,
)
from transformers import AutoTokenizer

from vllm_gr.config.parser import gr_config_to_mapping, load_gr_config

ROUTE = "/v1/completions"


def _request(base_url, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    opener = build_opener(ProxyHandler({}))
    return opener.open(
        Request(base_url + path, data, headers={"Content-Type": "application/json"}),
        timeout=2 if data is None else 30,
    )


def _wait_until_ready(process, base_url):
    deadline = time.monotonic() + 95
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("The loopback MLU server exited during startup")
        try:
            with _request(base_url, "/health") as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.4)
    raise TimeoutError("The loopback MLU server did not become ready")


def _completion(base_url, prompt, budget, profile):
    payload = {
        "model": profile.name,
        "prompt": prompt,
        "use_beam_search": True,
        "n": profile.width,
        "temperature": 0,
        "max_tokens": budget + len(profile.boundary_tokens),
        "ignore_eos": True,
        "stream": False,
        "return_token_ids": True,
    }
    if profile.boundary_tokens:
        payload["vllm_xargs"] = profile.boundary_tokens
    return _request(
        base_url,
        ROUTE,
        payload,
    )


def _verify_requests(base_url, offline, profile):
    records = {entry["case"]: entry for entry in offline["requests"]}
    cold, cached, distinct = records["cold"], records["cached"], records["below_boundary"]
    assert cold["prompt_token_ids"] != distinct["prompt_token_ids"]
    try:
        with _completion(base_url, cold["prompt_token_ids"], 2, profile):
            raise AssertionError("Expected the wrong token budget to be rejected")
    except HTTPError as error:
        with error:
            rejection = {"status": error.code, "body": json.load(error)}
        assert rejection["status"] == 400, rejection
        assert "effective generation length 2" in rejection["body"]["error"]["message"], rejection

    def verify(record):
        try:
            with _completion(base_url, record["prompt_token_ids"], 3, profile) as response:
                assert response.status == 200
                result = json.load(response)
        except HTTPError as error:
            with error:
                raise RuntimeError(f"HTTP {error.code}: {error.read().decode()}") from error
        choices = result["choices"]
        expected = record["sequences"]
        assert [choice["index"] for choice in choices] == list(range(len(expected))), result
        assert [choice["token_ids"] for choice in choices] == expected, result
        assert all(choice["finish_reason"] == "length" for choice in choices), result
        return {"case": record["case"], "id": result["id"], "choices": choices}

    sequential = verify(cold)
    with ThreadPoolExecutor(max_workers=2) as executor:
        concurrent = list(executor.map(verify, (cached, distinct)))
    assert len({entry["id"] for entry in [sequential, *concurrent]}) == 3
    return {"invalid_budget": rejection, "sequential": sequential, "concurrent": concurrent}


def _stop_server(process):
    exit_code = process.poll()
    if exit_code is None:
        process.terminate()
        try:
            exit_code = process.wait(timeout=20)
        except subprocess.TimeoutExpired as error:
            process.kill()
            process.wait(timeout=5)
            raise RuntimeError("The loopback MLU server required a forced shutdown") from error
    if exit_code not in (0, -signal.SIGTERM):
        raise RuntimeError(f"The loopback MLU server exited with status {exit_code}")


def run(model, work, offline, profile=DEFAULT_PROFILE, *, gr_cli=False):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    _, artifact, artifact_digest, tokenizer_digest = fixture(tokenizer, model, work, profile)
    assert offline["status"] == "passed"
    assert offline.get("profile", "qwen3") == profile.name
    assert offline.get("width", WIDTH) == profile.width
    assert offline.get("decode_graph", False) == profile.decode_graph
    assert offline.get("prefill_graph", False) == profile.prefill_graph
    assert offline.get("paged_decode", False) == profile.paged_decode
    assert offline["artifact_digest"] == artifact_digest
    assert offline["tokenizer_digest"] == tokenizer_digest
    options = engine_options(model, profile.width)
    options.pop("model")
    config = {name.replace("_", "-"): value for name, value in options.items()}
    config["attention-config"] = {"backend": "CUSTOM"}
    beam_config = beam_profile(
        artifact,
        artifact_digest,
        tokenizer_digest,
        profile.width,
        decode_graph=profile.decode_graph,
        prefill_graph=profile.prefill_graph,
        paged_decode=profile.paged_decode,
    )
    if gr_cli:
        config["gr"] = beam_config
    else:
        config.pop("enable-chunked-prefill")
        config["additional-config"] = {
            "vllm_gr": gr_config_to_mapping(load_gr_config(overrides=beam_config)),
        }
    config_path = work / "serve.yaml"
    config_path.write_text(json.dumps(config))
    with socket.socket() as address:
        address.bind(("127.0.0.1", 0))
        port = address.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    command = [
        sys.executable,
        str(Path(sys.executable).with_name("vllm")),
        "serve",
        str(model),
        "--config",
        str(config_path),
        "--gr" if gr_cli else "--no-enable-chunked-prefill",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        profile.name,
    ]
    log_path = work / "server.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            try:
                _wait_until_ready(process, base_url)
                requests = _verify_requests(base_url, offline, profile)
            except BaseException as original_error:
                try:
                    _stop_server(process)
                except Exception as shutdown_error:
                    original_error.add_note(f"Server shutdown also failed: {shutdown_error}")
                raise
            else:
                _stop_server(process)
        except Exception:
            print(log_path.read_text(errors="replace"), file=sys.stderr)
            raise
    return {
        "status": "passed",
        "profile": profile.name,
        "width": profile.width,
        "decode_graph": profile.decode_graph,
        "prefill_graph": profile.prefill_graph,
        "paged_decode": profile.paged_decode,
        "gr_cli": gr_cli,
        "route": ROUTE,
        "artifact_digest": artifact_digest,
        **requests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--offline-report", type=Path, required=True)
    parser.add_argument("--gr-cli", action="store_true", help="Launch using the native --gr entry")
    add_profile_arguments(parser)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization to enable Beam checks")
    profile = resolve_profile(parser, args)
    offline = json.loads(args.offline_report.read_text())
    with TemporaryDirectory(prefix="mlu-beam-http-") as directory:
        report = run(args.model, Path(directory), offline, profile, gr_cli=args.gr_cli)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
