# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host checks for scheduled widths in the Qwen3.5 Dense ACL graph chain."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.ascend.test_qwen35_admission import _dense_config, _graph_plan, _request
from tests.ascend.test_qwen35_graph_cpu import _layer, _manager, _prompt
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.npu.qwen35.config import validate_deployment
from vllm_gr.v1.beam.admission import validate_session_gdn_request

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

_SCHEDULES = (
    pytest.param((4, 16, 8), (4, 4, 4), id="expand-before-decode"),
    pytest.param((20, 8, 16), (20, 4, 4), id="shrink-before-decode"),
    pytest.param((16, 32, 256), (16, 16, 16), id="wide-output-only"),
)


def test_budget_applies_to_decode_inputs_only(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _dense_config(graph=True)
    config.scheduler_config.max_num_batched_tokens = 192
    candidates = (16, 16, 16)
    plan = _graph_plan((16, 16, 256), candidates)
    validate_deployment(config, plan)
    manager = _manager(monkeypatch, (128,), incremental=True, plan=plan, budget=192)
    assert manager.width == 256
    assert manager.input_widths == (16, 16)
    assert manager.decode_shapes == ((1, 16),)

    too_wide = _graph_plan((16, 256, 16), candidates)
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        validate_deployment(config, too_wide)
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        _manager(monkeypatch, (128,), incremental=True, plan=too_wide, budget=192)


@pytest.mark.parametrize("widths,candidates", _SCHEDULES)  # type: ignore[misc]
def test_dense_dynamic_graph_admission(
    widths: tuple[int, ...], candidates: tuple[int, ...]
) -> None:
    config = _dense_config(graph=True)
    gr = _graph_plan(widths, candidates)
    validate_deployment(config, gr)
    request = _request(128, width=max(widths))
    params = request.beam_params
    params.dynamic_beam_widths = widths
    params.per_parent_beam_widths = candidates
    params.candidate_width = max(candidates)
    validate_session_gdn_request(config, gr, request)

    with pytest.raises(ValueError, match="scheduled Decode inputs"):
        validate_deployment(config, replace(gr, beam_graph_widths=(1,)))
    for name, value in (
        ("dynamic_beam_widths", None),
        ("dynamic_beam_widths", (widths[0], widths[0], widths[2])),
        ("per_parent_beam_widths", (*candidates[:2], 3)),
        ("beam_width", max(widths) + 1),
    ):
        bad = SimpleNamespace(**{**vars(params), name: value})
        with pytest.raises(GRDeviceRequestError, match="captured Beam schedule"):
            invalid = SimpleNamespace(items=request.items, beam_params=bad)
            validate_session_gdn_request(config, gr, invalid)


@pytest.mark.parametrize("widths,candidates", _SCHEDULES)  # type: ignore[misc]
def test_dense_dynamic_capture_and_replay(
    monkeypatch: pytest.MonkeyPatch, widths: tuple[int, ...], candidates: tuple[int, ...]
) -> None:
    first, second, final = widths
    manager = _manager(
        monkeypatch,
        (128,),
        incremental=True,
        gdn_layers=(_layer(),),
        plan=_graph_plan(widths, candidates),
        budget=192,
    )
    layer = manager.layers[0]
    assert manager.capture_startup()
    status = manager.status()
    assert status["dynamic_beam"] and not manager.compact_conv
    assert status["decode_shapes"] == [(1, first), (1, second)]
    assert status["decode_input_widths"] == [first, second]
    for step, width in enumerate((first, second)):
        counts = status["capture_stats"][f"decode{step}"]
        assert counts["input_rows"] == counts["suffix_rows"] == width
        assert counts["parent_rows"] == (1 if step == 0 else first)
    with pytest.raises(ValueError, match="Wrong suffix shape"):
        manager.decode_bank(1, final, 2)

    ids = torch.arange(128)
    manager.replay(ids, ids, _prompt(manager))
    layer.parents = torch.zeros(first, dtype=torch.long)
    inputs = torch.arange(first)
    manager.replay(inputs, inputs, manager.decode[1, first, 0].metadata)
    source, target = (manager.decode_bank(1, width, 2) for width in (first, second))
    assert source is not target
    parents = torch.arange(second) * first // second
    with torch.inference_mode():
        source.storage[0, 0, 0, :, 0, 0, 0].copy_(inputs)
        source.reorder_to(target, parents[None, :])
    assert torch.equal(target.storage[0, 0, 0, :, 0, 0, 0], parents.float())

    layer.parents = parents
    meta = manager.decode[1, second, 1].metadata
    with pytest.raises(RuntimeError, match="decode geometry"):
        manager.replay(inputs, inputs, meta)
    assert manager.expect == 1 and manager.per_step == [1, 0]
    rows = torch.arange(second)
    manager.replay(rows, rows, meta)
    assert torch.equal(manager._parents[1], parents)
    assert manager.per_step == [1, 1] and manager.expect == -1
