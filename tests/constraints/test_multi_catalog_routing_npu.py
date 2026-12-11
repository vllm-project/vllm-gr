# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Host contracts for request-local NPU Trie routing outside model graphs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("count", [1, 2, 5])
def test_npu_startup_publishes_the_loaded_backend_count_not_a_config_guess(
    count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.engine.core import loaded_constraint_trie_count
    from vllm_gr.v1.engine.engine_core_patch import make_patched_engine_init

    # Readiness is covered through native RPCs in test_worker_readiness.
    readiness_gate = Mock()
    monkeypatch.setattr(
        "vllm_gr.v1.engine.worker_readiness.verify_engine_backend_readiness", readiness_gate
    )
    backend = SimpleNamespace(
        info=SimpleNamespace(table_metadata=SimpleNamespace(trie_count=count))
    )
    worker = SimpleNamespace(model_runner=SimpleNamespace(constraint_backend=backend))
    engine = SimpleNamespace()

    def initialize(owner: Any) -> None:
        owner.vllm_config = SimpleNamespace(
            device_config=SimpleNamespace(device="npu"),
            additional_config={
                "vllm_gr": {"gr": {"beam_width": [128] * 3, "candidate_width": [128] * 3}}
            },
        )
        owner.scheduler = SimpleNamespace()
        owner.model_executor = SimpleNamespace(
            collective_rpc=Mock(side_effect=lambda function: [function(worker)])
        )

    make_patched_engine_init(initialize)(engine)
    readiness_gate.assert_called_once_with(engine)
    assert engine._gr_trie_count == engine.scheduler._gr_trie_count == count
    engine.model_executor.collective_rpc.assert_called_once_with(loaded_constraint_trie_count)


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("bad_root", ["outside", -1, True])
def test_npu_core_rejects_invalid_later_member_before_queueing_and_accepts_retry(
    count: int, bad_root: Any
) -> None:
    from queue import Queue

    import msgspec

    from tests.helpers.beam_requests import make_multi_batch_request
    from tests.helpers.gr_config import publish_test_limits
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.engine.core import _handle_submit_gr_session
    from vllm_gr.v1.engine.wire import register_engine_core_request_types

    register_engine_core_request_types()
    core = SimpleNamespace(
        _gr_trie_count=count,
        input_queue=Queue(),
        vllm_config=SimpleNamespace(
            device_config=SimpleNamespace(device="npu"), additional_config={}
        ),
    )
    publish_test_limits(core.vllm_config, "npu")
    request = make_multi_batch_request()
    bad = msgspec.structs.replace(
        request,
        items=(
            request.items[0],
            msgspec.structs.replace(
                request.items[1], trie_id=count if bad_root == "outside" else bad_root
            ),
        ),
    )
    with pytest.raises(GRAdmissionError, match="trie_id"):
        _handle_submit_gr_session(core, bad)
    assert core.input_queue.empty()
    good = msgspec.structs.replace(
        request,
        items=(
            msgspec.structs.replace(request.items[0], trie_id=count - 1),
            request.items[1],
        ),
    )
    _handle_submit_gr_session(core, good)
    assert core.input_queue.get_nowait()[1] is good
    assert core.input_queue.empty()
