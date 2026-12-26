# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Export synthetic v2 messages or verify an independently encoded request."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import msgspec
import numpy as np
import vllm
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, EngineCoreRequestType, FinishReason
from vllm.v1.serial_utils import MsgpackEncoder

from tests.helpers.beam_requests import make_batch_request, make_multi_batch_request
from vllm_gr.v1.beam import batch_contracts as beam
from vllm_gr.v1.engine.codec import build_engine_core_decoders, decode_engine_core_payload
from vllm_gr.v1.engine.wire import register_engine_core_request_types

CASES = ("01-single", "02-batch", "03-aux", "06-columns", "07-rejected")
ROOT = Path(__file__).parents[1] / "fixtures/gr_wire/v0.34.0/v2"


def request_for(case):
    batch = make_batch_request() if case == "01-single" else make_multi_batch_request()
    items = tuple(
        msgspec.structs.replace(item, trie_id=7 + i) for i, item in enumerate(batch.items)
    )
    return msgspec.structs.replace(batch, items=items)


def terminal(batch, case):
    if case == "07-rejected":
        return beam.admission_rejected(batch.batch_id, "queue full")
    outputs = []
    for i, item in enumerate(batch.items):
        tokens = np.arange(12, dtype="<i4").reshape(4, 3) + 100 * (i + 1)
        scores = np.array([-0.25, -0.5, -1, -2], dtype="<f4")
        parents = np.array([[0, j, j] for j in range(4)], dtype="<i4")
        if case == "06-columns":
            rows = beam.BeamSequenceColumns(
                4, 3, tokens.tobytes(), scores.tobytes(), parents.tobytes()
            )
        else:
            rows = tuple(
                beam.BeamOutputSequence(
                    tuple(t.tolist()), float(s), tuple(p.tolist()), "length", None
                )
                for t, s, p in zip(tokens, scores, parents, strict=True)
            )
        outputs.append(beam.BeamRequestOutput(i, item.request.request_id, rows))
    return beam.BeamBatchResult(
        batch.protocol_version, batch.batch_id, beam.BeamBatchOutput(tuple(outputs)), None
    )


def record(frame):
    return {"length": len(bytes(frame)), "base64": base64.b64encode(bytes(frame)).decode()}


def samples(case):
    register_engine_core_request_types()
    if vllm.__version__.split("+")[0] != "0.34.0":
        raise ValueError("v0.34.0 fixtures require matching vLLM")
    batch = request_for(case)
    for item in batch.items:
        item.request.client_index = 2
        item.request.current_wave = 5
    beam.validate_beam_batch_request(batch)
    result = terminal(batch, case)
    beam.validate_terminal_beam_batch_result(batch, result)
    out = EngineCoreOutput(
        batch.batch_id,
        [],
        finish_reason=FinishReason.ERROR if result.failure else FinishReason.LENGTH,
        kv_transfer_params={"gr_batch_result": result},
    )
    envelope = EngineCoreOutputs(outputs=[out], finished_requests={batch.batch_id}, timestamp=1.0)
    threshold = 16 if case == "03-aux" else 4096
    encoder = MsgpackEncoder(size_threshold=threshold)
    params = batch.beam_params
    data = {
        "input.json": dict(
            client_index=2,
            current_wave=5,
            threshold=threshold,
            beam_width=params.beam_width,
            max_tokens=params.max_tokens,
            items=[
                dict(
                    id=x.request.request_id,
                    tokens=x.request.prompt_token_ids.tolist(),
                    trie_id=x.trie_id,
                )
                for x in batch.items
            ],
        ),
        "request.frames.json": [
            record(EngineCoreRequestType.SUBMIT_GR_SESSION.value),
            *map(record, encoder.encode(batch)),
        ],
        "response.frames.json": list(map(record, encoder.encode(envelope))),
        "expected.json": msgspec.json.decode(
            msgspec.json.encode(beam.materialize_beam_result(result))
        ),
    }
    data["manifest.json"] = dict(
        case=case,
        generator="tests.helpers.gr_wire_samples",
        gr="529be4b630684ebe05e0f24a82738024c4939927",
        vllm="62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
        protocol=batch.protocol_version,
        fields=list(batch.__struct_fields__),
        threshold=threshold,
        failure_stage="admission" if result.failure else None,
        sha256={
            k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
            for k, v in data.items()
        },
    )
    return data


def verify(reference, request):
    register_engine_core_request_types()
    frames = []
    for entry in json.loads(request.read_text()):
        raw = base64.b64decode(entry["base64"], validate=True)
        if len(raw) != entry["length"]:
            raise ValueError("wrong frame length")
        frames.append(raw)
    if len(frames) < 2 or frames[0] != b"\x0a":
        raise ValueError("expected SUBMIT_GR_SESSION")
    expected = json.loads((reference / "request.frames.json").read_text())
    if list(map(record, frames[2:])) != expected[2:]:
        raise ValueError("unexpected auxiliary buffers")
    # Ignore map header width, but require the same ndarray references and types.
    body = msgspec.msgpack.decode(frames[1])
    original = msgspec.msgpack.decode(base64.b64decode(expected[1]["base64"]))
    if msgspec.msgpack.encode(body) != msgspec.msgpack.encode(original):
        raise ValueError("unexpected MessagePack fields or frame references")
    decoded = decode_engine_core_payload(
        build_engine_core_decoders(None), EngineCoreRequestType(frames[0]), frames[1:]
    )
    beam.validate_beam_batch_request(decoded)
    threshold = json.loads((reference / "input.json").read_text())["threshold"]
    canonical = [
        record(frames[0]),
        *map(record, MsgpackEncoder(size_threshold=threshold).encode(decoded)),
    ]
    if canonical != expected:
        raise ValueError("decoded request differs from Python reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--case", choices=CASES, required=True)
    export.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.reference, args.request)
    else:
        files = samples(args.case)
        args.out.mkdir(parents=True, exist_ok=False)
        for name, data in files.items():
            (args.out / name).write_text(json.dumps(data, indent=2) + "\n")
