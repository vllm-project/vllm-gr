# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise the actual GR submit path up to the engine socket."""

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgspec
import numpy as np
import pytest
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.serial_utils import MsgpackEncoder

from tests.helpers.gr_wire_samples import CASES, ROOT, record, request_for, samples, verify
from vllm_gr.v1.beam.batch_contracts import validate_beam_batch_request
from vllm_gr.v1.engine.codec import build_engine_core_decoders, decode_engine_core_payload
from vllm_gr.v1.engine.core_client import submit_gr_session_async
from vllm_gr.v1.engine.wire import register_engine_core_request_types


@pytest.mark.parametrize("wave", [None, 5])
def test_one_submission_for_ragged_batch(wave):
    register_engine_core_request_types()
    batch = request_for("02-batch")
    client = SimpleNamespace(
        client_index=2,
        get_core_engine_for_request=Mock(return_value=b"engine-0"),
        _send_input=AsyncMock(),
        _ensure_output_queue_task=Mock(),
    )
    if wave is not None:
        client.current_wave = wave
    asyncio.run(submit_gr_session_async(client, batch))
    client.get_core_engine_for_request.assert_called_once_with(batch.items[0].request)
    client._send_input.assert_called_once()
    client._send_input.assert_awaited_once()
    kind, payload, engine = client._send_input.call_args.args
    assert kind is EngineCoreRequestType.SUBMIT_GR_SESSION and kind.value == b"\x0a"
    assert engine == b"engine-0" and payload is batch
    client._ensure_output_queue_task.assert_called_once_with()
    decoded = decode_engine_core_payload(
        build_engine_core_decoders(None), kind, MsgpackEncoder().encode(payload)
    )
    validate_beam_batch_request(decoded)
    assert decoded.batch_id == "session-0"
    assert len(decoded.items) == 2
    for i, item in enumerate(decoded.items):
        req = item.request
        assert (item.item_index, item.trie_id) == (i, 7 + i)
        assert req.request_id == ("session-0", "session-0:1")[i]
        assert (req.client_index, req.current_wave) == (2, wave or 0)
        np.testing.assert_array_equal(req.prompt_token_ids, ([1, 2, 3], [4, 5])[i])


@pytest.mark.parametrize("case", CASES)
def test_python_reference(case):
    path = ROOT / case
    for name, data in samples(case).items():
        assert data == json.loads((path / name).read_text()), name
    verify(path, path / "request.frames.json")


def test_bad_auxiliary_reference(tmp_path):
    path = ROOT / "03-aux"
    frames = json.loads((path / "request.frames.json").read_text())
    batch = msgspec.msgpack.decode(base64.b64decode(frames[1]["base64"]))
    batch[2][0][1][1][2] = 99
    frames[1] = record(msgspec.msgpack.encode(batch))
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(frames))
    with pytest.raises(ValueError, match="frame references"):
        verify(path, broken)


pytestmark = pytest.mark.cpu_test
