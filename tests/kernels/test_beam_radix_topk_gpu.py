# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exact request-level Top-K comparisons against a stable CPU FP32 oracle."""

# mypy: disallow-untyped-decorators=False

from dataclasses import replace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from tests.helpers.topk_reference import stable_beam_topk_reference as _fp32_reference
from tests.kernels.beam_runner_test_utils import make_request_runner as _runtime
from tests.kernels.test_beam_search_runner_gpu import _write_kv
from vllm_gr.ops.cuda.beam_radix_topk import (
    BeamRadixScratch,
    allocate_beam_radix_scratch,
    beam_radix_topk_out,
)
from vllm_gr.ops.cuda.beam_selection import (
    BeamSelectionScratch,
    _hierarchical_topk_out,
    allocate_beam_selection_scratch,
)
from vllm_gr.v1.attention.backends.cuda.context import CudaBeamAttentionContext
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.beam.session import BeamSearchSession
from vllm_gr.v1.worker.cuda import beam_search_runner, selection_timing
from vllm_gr.v1.worker.cuda.beam_search_runner import (
    BeamBatchSearchRunner,
    BeamCandidateBatch,
    BeamSearchRunner,
)
from vllm_gr.v1.worker.cuda.beam_selection_graph import BeamSelectionGraph
from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import BeamPostprocessWorkspace

pytestmark = [
    pytest.mark.l2,
    pytest.mark.gpu_test,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
]


def _assert_result(
    result: tuple[torch.Tensor, torch.Tensor, int],
    reference: tuple[torch.Tensor, torch.Tensor],
) -> None:
    scores, indices, stride = result
    batch, winners = reference[0].shape
    assert scores.dtype == torch.float32 and indices.dtype == torch.int32
    assert scores.stride(0) == indices.stride(0) == stride
    actual_scores = scores[:batch, :winners].cpu().contiguous().view(torch.int32)
    assert torch.equal(indices[:batch, :winners].cpu(), reference[1])
    assert torch.equal(actual_scores, reference[0].view(torch.int32))


@pytest.mark.parametrize(
    "width,candidate_width,winners",
    [
        (128, 128, 128),
        (256, 256, 256),
        (512, 256, 512),
        (1024, 256, 1024),
        (1024, 257, 1024),
        (1024, 1024, 1024),
        (131, 11, 127),
        (7, 3, 25),
    ],
)
def test_radix_matches_current_merge_and_cpu_fp32(
    width: int, candidate_width: int, winners: int
) -> None:
    batch = 2
    generator = torch.Generator().manual_seed(20261115)
    shape = (batch * width, candidate_width)
    parent = torch.randn(batch * width, generator=generator).cuda()
    local = torch.randn(shape, generator=generator).cuda()
    valid = (torch.rand(shape, generator=generator) > 0.1).cuda()
    args = (parent, local, valid, batch, width, candidate_width, winners)
    reference = _fp32_reference(*args, mask_invalid_indices=True)
    baseline = allocate_beam_selection_scratch(
        batch, width, candidate_width, winners, parent.device
    )
    radix = allocate_beam_radix_scratch(batch, width, candidate_width, winners, parent.device)
    _assert_result(_hierarchical_topk_out(*args, baseline, mask_invalid_indices=True), reference)
    _assert_result(beam_radix_topk_out(*args, radix, mask_invalid_indices=True), reference)


@pytest.mark.parametrize("mask_invalid_indices", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_radix_ties_nonfinite_and_invalid(mask_invalid_indices: bool, masked: bool) -> None:
    batch, width, candidate_width, winners = 3, 129, 3, 97
    parent = torch.full((batch * width,), -0.0, device="cuda")
    local = torch.zeros((batch, width * candidate_width), device="cuda")
    # More tied scores than the output can hold, with signed zero on both sides.
    local[0, ::2] = -0.0
    local[0, 320] = float("inf")
    local[0, 380] = 1.0
    # A sparse row mixes finite, -inf and NaN candidates.
    local[1, 1] = float("nan")
    local[1, 385] = -float("inf")
    local[1, 386] = -1
    valid = torch.zeros_like(local, dtype=torch.bool)
    valid[0, 2::3] = True
    valid[1, [1, 385, 386]] = True

    flat_local = local.reshape(-1, candidate_width)
    flat_valid = valid.reshape_as(flat_local) if masked else None
    args = (parent, flat_local, flat_valid, batch, width, candidate_width, winners)
    scratch = allocate_beam_radix_scratch(batch, width, candidate_width, winners, parent.device)
    reference = _fp32_reference(*args, mask_invalid_indices=mask_invalid_indices)
    _assert_result(
        beam_radix_topk_out(*args, scratch, mask_invalid_indices=mask_invalid_indices),
        reference,
    )


@pytest.mark.parametrize(("width", "candidate_width"), [(128, 64), (1024, 1024)])
def test_radix_graph_replay_resets_workspace_and_reads_new_candidates(
    width: int, candidate_width: int
) -> None:
    batch, winners = 2, width
    generator = torch.Generator().manual_seed(20261115)
    shape = (batch * width, candidate_width)
    parent = torch.randn(batch * width, generator=generator).cuda()
    local = torch.randn(shape, generator=generator).cuda()
    valid = torch.ones_like(local, dtype=torch.bool)
    scratch = allocate_beam_radix_scratch(batch, width, candidate_width, winners, parent.device)
    args = (parent, local, valid, batch, width, candidate_width, winners)
    beam_radix_topk_out(*args, scratch, mask_invalid_indices=True)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = beam_radix_topk_out(*args, scratch, mask_invalid_indices=True)
    graph.replay()
    _assert_result(captured, _fp32_reference(*args, mask_invalid_indices=True))

    valid.zero_()
    valid[width:, ::3] = True
    parent.fill_(1.0)
    local.zero_()
    local[-1, 0] = 2.0
    graph.replay()
    _assert_result(captured, _fp32_reference(*args, mask_invalid_indices=True))


def test_radix_rejects_incompatible_inputs_and_scratch_before_launch() -> None:
    batch, width, candidates = 2, 4, 3
    parent = torch.zeros(batch * width, device="cuda")
    local = torch.zeros((batch * width, candidates), device="cuda")
    valid = torch.ones_like(local, dtype=torch.bool)
    scratch = allocate_beam_radix_scratch(batch, width, candidates, width, parent.device)
    geometry = (batch, width, candidates, width)
    with pytest.raises(ValueError, match="top_logprobs"):
        beam_radix_topk_out(parent, local.t(), valid, *geometry, scratch)
    with pytest.raises(ValueError, match="cumulative_logprobs"):
        beam_radix_topk_out(parent[:-1], local, valid, *geometry, scratch)
    with pytest.raises(ValueError, match="candidate_valid_mask"):
        beam_radix_topk_out(parent, local, valid.int(), *geometry, scratch)
    with pytest.raises(ValueError, match="shape"):
        beam_radix_topk_out(parent, local, valid, batch, width, candidates, width - 1, scratch)
    bad_scratch = replace(scratch, better_offsets=scratch.better_offsets[:1])
    with pytest.raises(ValueError, match="better_offsets"):
        beam_radix_topk_out(parent, local, valid, *geometry, bad_scratch)


def _next_request(runner: BeamSearchRunner) -> BeamSearchRunner:
    runner.end_session()
    context = runner.session.context
    width = runner.state.beam_width
    slot = context.registry.allocate("next", width, 0)
    assert slot == runner.session.slot
    session = BeamSearchSession("next", slot, context)
    session.begin_session(width, 0, decision_index=0)
    state = BeamSearchState(
        context.decision,
        beam_width=width,
        max_new_tokens=3,
        candidate_width=runner.workspace.key.top_k,
    )
    return BeamSearchRunner(session, state, runner.workspace)


def _assert_same_state(actual: BeamSearchState, expected: BeamSearchState) -> None:
    for left, right in zip(
        (*actual.owned_tensors(), actual.sequence, actual.beam_scores),
        (*expected.owned_tensors(), expected.sequence, expected.beam_scores),
        strict=True,
    ):
        if left.dtype == torch.float32:
            left, right = left.view(torch.int32), right.view(torch.int32)
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.l2
@pytest.mark.parametrize("radix", [False, True])
@pytest.mark.parametrize("auto", [False, True])
def test_capture_refusal_uses_eager_fp32_selection(
    monkeypatch: pytest.MonkeyPatch,
    radix: bool,
    auto: bool,
) -> None:
    width = 4
    baseline = _runtime(width=width, steps=3)
    candidate = _runtime(width=width, steps=3)
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=1,
        beam_width=width,
        top_k=width,
        max_decode_steps=3,
        device=candidate.state.device,
        logits_dtype=torch.float16,
        enable_radix_topk=radix or auto,
    )
    if auto:
        workspace.auto_group = True
        workspace.eager_radix = radix
        workspace.graph_radix = not radix
    fallback = BeamSearchRunner(candidate.session, candidate.state, workspace)
    with monkeypatch.context() as capture:
        capture.setattr(
            torch.cuda,
            "graph",
            Mock(side_effect=RuntimeError("operation not supported when stream is capturing")),
        )
        fallback.capture_selection()
    assert workspace.selection_graphs == {}
    _assert_same_state(fallback.state, baseline.state)

    tokens = torch.arange(width, device="cuda", dtype=torch.int32)[None, :]
    scores = -tokens.float() / 8
    for runner in (baseline, fallback):
        runner.initialize_from_prefill(tokens, scores, torch.ones_like(tokens, dtype=torch.bool))
        _write_kv(runner)
    candidates = torch.arange(width * width, device="cuda", dtype=torch.int32).view(width, width)
    local_scores = -(candidates.float() % 7) / 4
    valid = torch.ones_like(candidates, dtype=torch.bool)
    reference = _fp32_reference(
        fallback.state.beam_scores.flatten(),
        local_scores,
        valid,
        1,
        width,
        width,
        width,
        mask_invalid_indices=True,
    )
    baseline.advance(candidates, local_scores, valid)
    eager_name = "beam_radix_topk_out" if radix else "_hierarchical_topk_out"
    with patch.object(
        beam_search_runner, eager_name, wraps=getattr(beam_search_runner, eager_name)
    ) as eager_select:
        fallback.advance(candidates, local_scores, valid)
    eager_select.assert_called_once()
    _assert_same_state(fallback.state, baseline.state)
    if radix:
        assert workspace.radix_scratch is not None
        selected = workspace.radix_scratch.scores, workspace.radix_scratch.indices
    else:
        # One tile needs no merge pass.
        selected = (
            workspace.selection_scratch.local_scores,
            workspace.selection_scratch.local_flat_indices,
        )
    _assert_result((*selected, selected[0].stride(0)), reference)
    baseline.end_session()
    fallback.end_session()


@pytest.mark.parametrize(
    ("width", "candidates", "radix", "auto"),
    [
        (64, 32, False, False),
        (128, 128, False, False),
        (512, 128, True, False),
        (1024, 256, True, False),
        (128, 128, True, True),
        (128, 128, False, True),
    ],
)
def test_startup_selection_graph_replays_current_candidates_across_requests(
    width: int, candidates: int, radix: bool, auto: bool
) -> None:
    eager = _runtime(width=width, candidate_width=candidates, steps=4)
    capture_input = _runtime(width=width, candidate_width=candidates, steps=4)
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=1,
        beam_width=width,
        top_k=candidates,
        max_decode_steps=4,
        device=capture_input.state.device,
        logits_dtype=torch.float16,
        enable_radix_topk=radix or auto,
    )
    if auto:
        workspace.auto_group = True
        workspace.graph_radix = radix
        workspace.eager_radix = not radix
    captured = BeamSearchRunner(capture_input.session, capture_input.state, workspace)
    captured.capture_selection()
    graph = workspace.selection_graphs[0]
    assert graph.scratch is (workspace.radix_scratch if radix else workspace.selection_scratch)
    eager_radix = not radix if auto else radix
    eager_name = "beam_radix_topk_out" if eager_radix else "_hierarchical_topk_out"
    _assert_same_state(captured.state, eager.state)

    columns = torch.arange(candidates, device="cuda", dtype=torch.int32)[None, :]
    rows = torch.arange(width, device="cuda", dtype=torch.int32)[:, None]
    flat = rows * candidates + columns
    prefill_scores = -columns.to(torch.float32) / candidates
    prefill_valid = torch.ones_like(columns, dtype=torch.bool)
    graph_scores = workspace.topk_scores[0]

    for request in range(2):
        if request:
            eager = _next_request(eager)
            captured = _next_request(captured)
        for runner in (eager, captured):
            runner.reset()
            runner.initialize_from_prefill(columns + request * width, prefill_scores, prefill_valid)
            for pool in runner.session.pools:
                pool.unshared_key.zero_()
                pool.unshared_value.zero_()

        for step in range(eager.state.max_new_tokens - 1):
            tokens = flat + (request * 4 + step + 1) * width * candidates
            scores = -((flat * (step + 1) + request) % 113).to(torch.float32) / 16
            valid = (columns + rows * 3 + step + request) % candidates < 4
            final = step == eager.state.max_new_tokens - 2
            _write_kv(eager)
            eager.advance(tokens, scores, valid, final_decode=final)
            _write_kv(captured)
            foreign_scores = request == 0 and step == 1
            if foreign_scores:
                # A fresh allocation must not replay using stale workspace scores.
                graph_scores.fill_(-100)
                replay_scores = scores
            else:
                graph_scores.copy_(scores)
                replay_scores = graph_scores

            with (
                patch.object(graph.graph, "replay", wraps=graph.graph.replay) as replay,
                patch.object(
                    beam_search_runner, eager_name, wraps=getattr(beam_search_runner, eager_name)
                ) as eager_select,
            ):
                captured.advance(tokens, replay_scores, valid, final_decode=final)
            assert replay.call_count == int(not foreign_scores and not final)
            assert eager_select.call_count == int(foreign_scores)
            assert captured.workspace.selection_graphs[0] is graph
            _assert_same_state(captured.state, eager.state)
            assert captured.state.error_code.item() == 0
            assert captured.state.num_generated_tokens.item() == step + 2
            for actual, expected in zip(captured.session.pools, eager.session.pools, strict=True):
                torch.testing.assert_close(
                    actual.unshared_key, expected.unshared_key, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    actual.unshared_value, expected.unshared_value, rtol=0, atol=0
                )

    captured.end_session()
    eager.end_session()


def _calibration_inputs(
    width: int = 128,
    k: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, BeamSelectionScratch, BeamRadixScratch]:
    device = torch.device("cuda:0")
    parent = torch.empty(width, device=device)
    scores = torch.empty((width, k), device=device)
    mask = torch.empty_like(scores, dtype=torch.bool)
    hierarchical = allocate_beam_selection_scratch(1, width, k, width, device)
    radix = allocate_beam_radix_scratch(1, width, k, width, device)
    return parent, scores, mask, hierarchical, radix


@pytest.mark.parametrize("mode", ["eager", "replay", "terminal"])
def test_group_calibration_checks_both_backends_before_timing(mode: str) -> None:
    inputs = _calibration_inputs()
    with patch.object(selection_timing, "fastest_cuda", return_value="radix") as timed:
        chosen, graph = beam_search_runner.calibrate_group(
            *inputs, capture=mode == "replay", terminal=mode == "terminal"
        )
    assert timed.call_args.args[0] == ["hierarchical", "radix"]
    assert chosen
    if mode != "replay":
        assert graph is None
        return
    parent, scores, mask, hierarchical, radix = inputs
    width = parent.numel()
    assert graph is not None and graph.scratch is radix
    scores.zero_()
    mask.fill_(True)
    mask[:, 0] = False
    reference = _hierarchical_topk_out(
        parent, scores, mask, 1, width, width, width, hierarchical, mask_invalid_indices=True
    )
    selected = graph.replay(parent, scores, mask, selection_width=width)
    assert selected is not None
    for actual, expected in zip(selected[:2], reference[:2], strict=True):
        assert torch.equal(
            actual.view(-1)[:width].view(torch.uint8), expected.view(-1)[:width].view(torch.uint8)
        )


def test_group_calibration_rejects_one_bit_score_difference() -> None:
    def flip_score_bit(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, int]:
        values, indices, stride = beam_radix_topk_out(*args, **kwargs)
        values.view(torch.int32)[0, 0].bitwise_xor_(1)
        return values, indices, stride

    with (
        patch(
            "vllm_gr.ops.cuda.beam_radix_topk.beam_radix_topk_out", side_effect=flip_score_bit
        ) as radix,
        patch.object(selection_timing, "fastest_cuda", return_value="hierarchical") as timed,
    ):
        chosen, graph = beam_search_runner.calibrate_group(*_calibration_inputs(), capture=False)
    radix.assert_called_once()
    timed.assert_called_once()
    assert timed.call_args.args[0] == ["hierarchical"]
    assert not chosen and graph is None


@pytest.mark.parametrize("mode", ["eager", "terminal", "replay"])
def test_group_calibration_rejects_wrong_cutoff_tie(mode: str) -> None:
    width = 128
    inputs = _calibration_inputs(width, 128)

    def prefer_last(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, int]:
        values, indices, stride = beam_radix_topk_out(*args, **kwargs)
        # Change only the tied last winner, keeping every score bit intact.
        # Use device operations so the fault also executes on graph replay.
        flat = args[1].view(-1)
        winner = indices[0, width - 1]
        tied = (winner == width - 1) & (flat[width - 1] == flat[-1])
        winner.masked_fill_(tied, flat.numel() - 1)
        return values, indices, stride

    with (
        patch("vllm_gr.ops.cuda.beam_radix_topk.beam_radix_topk_out", side_effect=prefer_last),
        patch.object(selection_timing, "fastest_cuda", return_value="hierarchical") as timed,
    ):
        chosen, graph = beam_search_runner.calibrate_group(
            *inputs, capture=mode == "replay", terminal=mode == "terminal"
        )
    assert timed.call_args.args[0] == ["hierarchical"]
    assert not chosen
    assert (graph is not None) == (mode == "replay")
    assert not inputs[2].all()  # The timed input has been restored.


def test_group_calibration_rejects_noop_hierarchical_replay() -> None:
    inputs = _calibration_inputs()
    capture = BeamSelectionGraph.capture
    noop = Mock()

    def capture_graph(*args: Any) -> BeamSelectionGraph:
        graph = capture(*args)
        assert graph is not None
        return replace(graph, graph=noop) if graph.scratch is inputs[3] else graph

    with (
        patch.object(BeamSelectionGraph, "capture", side_effect=capture_graph),
        patch.object(selection_timing, "fastest_cuda", return_value="radix") as timed,
    ):
        chosen, graph = beam_search_runner.calibrate_group(*inputs, capture=True)
    noop.replay.assert_called_once()
    assert timed.call_args.args[0] == ["radix"]
    assert chosen and graph is not None and graph.scratch is inputs[4]


def test_group_calibration_skips_reference_when_no_graph_survives() -> None:
    with (
        patch.object(BeamSelectionGraph, "capture", return_value=None) as capture,
        patch("vllm_gr.ops.cuda.beam_selection._hierarchical_topk_out") as reference,
        patch.object(selection_timing, "fastest_cuda") as timed,
    ):
        result = beam_search_runner.calibrate_group(*_calibration_inputs(), capture=True)
        assert result == (False, None)
        assert capture.call_count == 2
        reference.assert_not_called()
        timed.assert_not_called()


def test_group_calibration_requires_hierarchical_reference() -> None:
    from vllm.triton_utils import triton

    with (
        patch("vllm_gr.ops.cuda.beam_selection._hierarchical_topk_out") as reference,
        patch.object(selection_timing, "fastest_cuda") as timed,
    ):
        reference.side_effect = triton.runtime.errors.OutOfResources(2, 1, "shared memory")
        with pytest.raises(RuntimeError, match="hierarchical reference"):
            beam_search_runner.calibrate_group(*_calibration_inputs(), capture=False)
        timed.assert_not_called()


def test_terminal_calibration_rejects_graph_capture() -> None:
    with pytest.raises(ValueError, match="Terminal"):
        beam_search_runner.calibrate_group(*_calibration_inputs(), capture=True, terminal=True)


def test_terminal_calibration_k_one_keeps_ties_and_distinct_scores() -> None:
    inputs = _calibration_inputs(64, 1)
    with patch.object(
        selection_timing, "fastest_cuda", wraps=selection_timing.fastest_cuda
    ) as timed:
        chosen, graph = beam_search_runner.calibrate_group(*inputs, capture=False, terminal=True)
    assert timed.call_args.args[0] == ["hierarchical", "radix"]
    assert isinstance(chosen, bool) and graph is None
    scores = inputs[1]
    finite = scores[torch.isfinite(scores)]
    assert 1 < finite.unique().numel() < finite.numel()


def _batch_runner(
    layout: BeamBatchExecutionView, *, enable_radix_topk: bool
) -> BeamBatchSearchRunner:
    width, candidates = layout.beam_width, layout.candidate_top_k
    device, dtype = torch.device("cuda"), torch.float16
    context = CudaBeamAttentionContext(layout.batch_size, width, 1, 3, 8, 2, device, dtype)
    state = BeamSearchState(
        context.decision, beam_width=width, max_new_tokens=3, candidate_width=candidates
    )
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=layout.batch_size,
        beam_width=width,
        top_k=candidates,
        max_decode_steps=3,
        device=device,
        logits_dtype=dtype,
        enable_radix_topk=enable_radix_topk,
    )
    runners = []
    for index, request_id in enumerate(layout.request_ids):
        prompt_tokens = layout.num_prompt_tokens_by_request[index]
        slot = context.registry.allocate(request_id, width, prompt_tokens)
        session = BeamSearchSession(request_id, slot, context)
        session.begin_session(width, prompt_tokens, decision_index=index)
        state.reset(index)
        runners.append(
            BeamSearchRunner(session, state, workspace, state_index=index, workspace_index=index)
        )
    return BeamBatchSearchRunner(tuple(runners), layout)


@pytest.mark.parametrize("enable_radix", [False, True])
def test_batched_decode_shares_selection_scratch_between_replay_and_eager(
    enable_radix: bool,
) -> None:
    width, candidates = 9, 7
    prefill = BeamBatchExecutionView(
        session_id="batch",
        dispatch_id=0,
        stage_index=0,
        kind="prefill",
        decode_step=None,
        owner_generation=0,
        request_ids=("first", "second"),
        num_prompt_tokens_by_request=(1, 1),
        beam_width=width,
        produces_output=True,
        candidate_width=candidates,
    )
    baseline = _batch_runner(prefill, enable_radix_topk=False)
    captured = _batch_runner(prefill, enable_radix_topk=enable_radix)
    captured.runners[0].capture_selection()
    workspace = captured.workspace
    assert baseline.workspace.radix_scratch is None
    assert set(workspace.selection_graphs) == {0}
    scratch = workspace.radix_scratch if enable_radix else workspace.selection_scratch
    assert workspace.selection_graphs[0].scratch is scratch
    eager_name = "beam_radix_topk_out" if enable_radix else "_hierarchical_topk_out"

    tokens = torch.arange(2 * candidates, device="cuda", dtype=torch.int32).view(2, candidates)
    scores = -tokens.to(torch.float32) / 16
    initial = BeamCandidateBatch(prefill, tokens, scores, torch.ones_like(tokens, dtype=torch.bool))
    baseline.initialize_from_prefill(initial)
    captured.initialize_from_prefill(initial)
    _assert_same_state(baseline.state, captured.state)

    flat = torch.arange(2 * width * candidates, device="cuda", dtype=torch.int32)
    flat = flat.view(2 * width, candidates)
    graph_scores = workspace.topk_scores.view(2 * width, candidates)
    graph = workspace.selection_graphs[0].graph
    # Row 0 replays and row 1 runs eagerly. The final step needs no live beams.
    for step, expected_calls in enumerate((1, 0)):
        decode = replace(
            prefill, kind="decode", stage_index=step + 1, dispatch_id=step + 1, decode_step=step
        )
        tokens = flat + (step + 1) * flat.numel()
        scores = -((flat * 3 + step) % 23).to(torch.float32) / 16
        valid = (flat + step) % 3 != 0
        graph_scores.copy_(scores)
        for batch in (baseline, captured):
            for runner in batch.runners:
                _write_kv(runner)
        baseline.advance(BeamCandidateBatch(decode, tokens, scores, valid))
        with (
            patch.object(graph, "replay", wraps=graph.replay) as replay,
            patch.object(
                beam_search_runner, eager_name, wraps=getattr(beam_search_runner, eager_name)
            ) as eager_select,
        ):
            captured.advance(BeamCandidateBatch(decode, tokens, graph_scores, valid))
        assert replay.call_count == expected_calls
        assert eager_select.call_count == expected_calls
        _assert_same_state(baseline.state, captured.state)
        assert not torch.any(captured.state.error_code)

    assert torch.all(captured.state.is_finished)
    assert torch.all(captured.state.num_completed > 0)
    captured.end_session()
    baseline.end_session()
