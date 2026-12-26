# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""A session's step-2 exclusions: kernel arguments and the emptied-prompt failure."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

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


def _exclusions(*, unconstrained: bool = False, applied: bool = True) -> module.Step2Exclusions:
    exclusions = module.Step2Exclusions(
        _LISTS, device=_CPU, widths=(2, 4), max_rows=16, unconstrained=unconstrained
    )
    exclusions.applied = applied
    return exclusions


@pytest.mark.parametrize("unconstrained", [False, True])  # type: ignore[misc]
def test_the_select_op_fixes_the_nan_policy_of_mask_and_prewarm(
    monkeypatch: pytest.MonkeyPatch, unconstrained: bool
) -> None:
    mask, rescore, prewarm = Mock(), Mock(), Mock()
    monkeypatch.setattr(module, "mask_sid_exclusions_", mask)
    monkeypatch.setattr(module, "rescore_sid_exclusions_", rescore)
    monkeypatch.setattr(module, "prewarm_sid_exclusions", prewarm)
    exclusions = _exclusions(unconstrained=unconstrained, applied=False)
    prefixes = torch.zeros((6, 3), dtype=torch.int32)
    exclusions.mask_(torch.zeros((6, 5)), prefixes, torch.ones(6), width=2, vocab_offset=7)
    assert exclusions.listed == (1,) and mask.call_args.args[3].tolist() == [0, 0, 1, 1, 2, 2]
    # Only the rescore after the select op completes the list.
    assert not exclusions.applied
    candidates = (torch.zeros((6, 2), dtype=torch.int32), torch.zeros((6, 2)), torch.ones((6, 2)))
    catalog = None if unconstrained else module.Step2Catalog(*(torch.zeros(1),) * 3, 9, None)
    exclusions.rescore_(
        torch.zeros((6, 5)),
        torch.ones(6),
        candidates,
        torch.ones(6),
        vocab_offset=7,
        prefixes=prefixes,
        catalog=catalog,
    )
    assert exclusions.applied
    forwarded = rescore.call_args.kwargs
    assert forwarded["prefixes"] is prefixes
    if unconstrained:
        # The unconstrained op never keeps a -inf pick, so no row needs a child back.
        assert forwarded["catalog"].vocab_size == 1 and not forwarded["catalog"].children.any()
    else:
        assert forwarded["catalog"] is catalog
    # The table op turns a NaN or +inf logit into a NaN row; the unconstrained op drops it.
    assert mask.call_args.kwargs["poison_non_finite"] is not unconstrained
    config = SimpleNamespace(dtype=torch.bfloat16, head_dtype=torch.float32)
    module.prewarm_step2_exclusions(_CPU, config, unconstrained=unconstrained)
    assert prewarm.call_args == call(
        _CPU, logits_dtypes={torch.bfloat16, torch.float32}, poison_values=(not unconstrained,)
    )
    config = SimpleNamespace(dtype=torch.float16, head_dtype=None)
    module.prewarm_step2_exclusions(_CPU, config, unconstrained=unconstrained)
    assert prewarm.call_args.kwargs["logits_dtypes"] == {torch.float16}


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
