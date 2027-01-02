# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""A session's step-2 exclusions: kernel arguments and the emptied-prompt failure."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm_gr.entrypoints.beam_search.exceptions import (
    BeamSearchEmptiedPromptError,
    BeamSearchEngineError,
    failure_exception,
)
from vllm_gr.v1.beam.batch_contracts import BeamBatchFailure, BeamBatchResult
from vllm_gr.v1.beam.dispatch import GR_WORKER_RESULT_ATTR
from vllm_gr.v1.worker.cuda import sid_exclusions as module
from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import AsyncGPUBeamOutput

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_CPU = torch.device("cpu")
_LISTS = [None, np.array([[1, 4, 3]], dtype=np.int32), None]


def _exclusions(*, applied: bool = True) -> module.Step2Exclusions:
    exclusions = module.Step2Exclusions.build(_LISTS, device=_CPU, widths=(2, 4), max_rows=16)
    assert exclusions is not None
    exclusions.applied = applied
    return exclusions


def test_rescore_reads_what_the_mask_filled(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    for name in ("mask_sid_exclusions_", "rescore_sid_exclusions_"):
        monkeypatch.setattr(module, name, lambda *a, _n=name, **k: calls.update({_n: (a, k)}))
    assert module.Step2Exclusions.build([None, None], device=_CPU, widths=(2,), max_rows=4) is None
    exclusions = _exclusions(applied=False)
    assert exclusions.listed == (1,)
    logits, temperatures = torch.zeros((6, 5)), torch.ones(6)
    prefixes, counts = torch.zeros((6, 3), dtype=torch.int32), torch.zeros(6, dtype=torch.int32)
    candidates = (torch.zeros((6, 2), dtype=torch.int32), torch.zeros((6, 2)), torch.zeros((6, 2)))
    exclusions.mask_(logits, prefixes, temperatures, width=2, vocab_offset=7)
    # Only the rescore after the select op completes the list.
    assert not exclusions.applied
    catalog = module.Step2Catalog(*(torch.zeros(1, dtype=torch.int32),) * 3, 9, None)
    exclusions.rescore_(
        logits, temperatures, candidates, counts, vocab_offset=7, prefixes=prefixes, catalog=catalog
    )
    assert exclusions.applied

    (table, *mask_args), mask = calls["mask_sid_exclusions_"]
    assert table is exclusions.table and mask_args[:2] == [logits, prefixes]
    assert mask_args[2].tolist() == [0, 0, 1, 1, 2, 2] and mask_args[3] is temperatures
    assert mask["vocab_offset"] == 7
    # Sized by the engine's rows, whatever the lists hold.
    assert [buffer.numel() for buffer in mask["out"]] == [16] * 3
    (_, step2, rescored), rescore = calls["rescore_sid_exclusions_"]
    assert step2 is mask["out"] and rescored is logits and rescore["vocab_offset"] == 7
    assert rescore["temperatures"] is temperatures and rescore["valid_counts"] is counts
    assert (rescore["token_ids"], rescore["logprobs"]) == candidates[:2]
    assert rescore["prefixes"] is prefixes and rescore["catalog"] is catalog


def _converted(
    exclusions: Any, controls: list[int], counts: list[int], *, last: bool = True
) -> BeamBatchFailure:
    no_beams = BeamBatchFailure("no_valid_beams", "No valid final Beam candidates", 2)
    owner = SimpleNamespace(
        exclusions=exclusions,
        cancelled=False,
        bindings=tuple(SimpleNamespace(native_request_id=f"r{i}") for i in range(3)),
        final_output=SimpleNamespace(
            failure=lambda owner, result: result,
            consume=lambda owner, ready: BeamBatchResult(2, "s", None, no_beams),
            member_counts=lambda: counts,
        ),
    )
    metadata = SimpleNamespace(
        session_id="s",
        dispatch_id=1,
        stage_index=2,
        is_last_stage=last,
        output_device_state=None,
        owner_generation=0,
    )
    entry = SimpleNamespace(metadata=metadata, binding=SimpleNamespace(item_index=0))
    output = AsyncGPUBeamOutput(owner, SimpleNamespace(entries=(entry,)), 0, True)
    converted = output._convert([controls], final_ready=True)
    terminal = getattr(converted, GR_WORKER_RESULT_ATTR)["s"].terminal_result
    assert terminal.output is None
    return terminal.failure


# The fixed width path latches device error 5; the dynamic path packs a zero count.
@pytest.mark.parametrize("controls", [[1, 1, 5], [1, 1, 0]])  # type: ignore[misc]
def test_a_prompt_its_own_list_emptied_fails_the_request_as_a_client_error(
    controls: list[int],
) -> None:
    failure = _converted(_exclusions(), controls, [3, 0, 0])
    assert (failure.code, failure.item_index) == ("excluded_sids_emptied_prompt", 1)
    assert failure.message == "excluded_sids removed every candidate of prompt 1 at SID step 2"
    error = failure_exception(failure)
    # A client error of its own type, so the completion fallback can rename the prompt.
    assert type(error) is BeamSearchEmptiedPromptError and "prompt 1" in str(error)

    # Without a list, or with the listed prompt intact, the device's own failure stands.
    expected = "beam_device_error" if controls[2] else "no_valid_beams"
    assert _converted(None, controls, [3, 0, 0]).code == expected
    assert _converted(_exclusions(), controls, [3, 2, 0]).code == expected

    # A list the last stage never applied fails closed, as a server fault; a session that
    # stopped early had no SID step 2 to hide.
    unapplied = _exclusions(applied=False)
    if not controls[2]:
        failure = _converted(unapplied, controls, [3, 2, 0])
        assert failure.code == "excluded_sids_not_applied"
        assert type(failure_exception(failure)) is BeamSearchEngineError
    assert _converted(unapplied, controls, [3, 2, 0], last=False).code == expected
    # An unapplied list never takes the blame: the device error stays a server fault.
    if controls[2]:
        failure = _converted(unapplied, controls, [3, 0, 0])
        assert failure.code == "beam_device_error"
        assert type(failure_exception(failure)) is BeamSearchEngineError
