# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def,no-untyped-call,no-any-return,misc"
"""Array wire, native state, and native Prefill token ownership."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from vllm import SamplingParams
from vllm.v1.engine import EngineCoreRequest

from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchItem,
    BeamEngineCoreRequest,
)


def native(tokens: NDArray[np.signedinteger[Any]] | list[int]) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id="id",
        prompt_token_ids=tokens,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=3, ignore_eos=True, detokenize=False),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


@pytest.mark.parametrize("binary", [False, True])
def test_batch_keeps_canonical_arrays_without_copying_or_changing_flags(binary):
    source = np.array([1, 2, 3], dtype=np.int64)
    if binary:
        source = np.frombuffer(source.tobytes(), dtype="<i8")
    writable = source.flags.writeable
    native_request = native(source)
    values = {
        field: getattr(native_request, field) for field in EngineCoreRequest.__struct_fields__
    }
    item = BeamBatchItem(0, BeamEngineCoreRequest(**values))
    assert item.request.prompt_token_ids is source
    assert source.flags.writeable == writable


def test_legacy_list_input_converts_to_array_at_batch_boundary():
    request = BeamBatchItem(0, native([1, 2, 3])).request
    assert isinstance(request, BeamEngineCoreRequest)
    assert request.prompt_token_ids.dtype == np.int64
    np.testing.assert_array_equal(request.prompt_token_ids, [1, 2, 3])
    assert request.external_req_id == "id"


@pytest.mark.l1
def test_worker_prefill_input_owns_native_token_snapshot():
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.request import Request
    from vllm.v1.token_buffer import TokenBuffer

    from vllm_gr.v1.worker.gr_execution import worker_input

    source = np.array([1, 2, 3], dtype=np.int32)
    request = Request.from_engine_core_request(native(source), None)
    assert isinstance(request.prompt_token_ids, TokenBuffer)
    request.append_output_token_ids(4)
    scheduled = NewRequestData.from_request(request, ([1],), request.prefill_token_ids)
    output = SimpleNamespace(
        scheduled_new_reqs=[scheduled],
        num_scheduled_tokens={"id": 4},
        finished_req_ids=set(),
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
    )

    local = worker_input(output).scheduled_new_reqs[0]
    request.append_output_token_ids(5)
    source[0] = 0
    assert list(local.prompt_token_ids) == [1, 2, 3]
    assert list(local.prefill_token_ids) == [1, 2, 3, 4]


pytestmark = pytest.mark.cpu_test
