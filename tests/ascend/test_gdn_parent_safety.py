# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check the physical parent rows shared by Qwen3.5 GDN and suffix KV."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.npu import require_npu
from vllm_gr.platforms.npu import beam_runner
from vllm_gr.platforms.npu.beam_state import BeamState, PackedSuffixKV
from vllm_gr.platforms.npu.ops import xllm_beam
from vllm_gr.v1.beam.dispatch import GRStageKind


@pytest.mark.parametrize(  # type: ignore[misc]
    "device_name",
    [
        pytest.param("cpu", marks=[pytest.mark.l1, pytest.mark.cpu_test]),
        pytest.param("npu:0", marks=[pytest.mark.l2, pytest.mark.npu_test]),
    ],
)
@pytest.mark.parametrize("width,retained", [(128, 128), (64, 128), (128, 64)])  # type: ignore[misc]
def test_gdn_and_kv_only_follow_live_parents(
    monkeypatch: pytest.MonkeyPatch, device_name: str, width: int, retained: int
) -> None:
    workspace = None
    if device_name != "cpu":
        require_npu()
        from vllm_gr.platforms.npu.ops.beam_kernel import BeamAdvanceWorkspace

        workspace = BeamAdvanceWorkspace(1, 128, 128, 3, torch.device(device_name))

    device = torch.device(device_name)
    reorder = Mock()
    runner = SimpleNamespace(
        model=SimpleNamespace(reorder_gdn_state=reorder, clear_gdn_state=Mock()),
        beam_workspace=workspace,
        candidate_workspace=None,
        graph_manager=None,
        kv_cache=SimpleNamespace(caches={"layer": torch.empty(1, 2, 256, dtype=torch.bfloat16)}),
        device=device,
    )
    execution = beam_runner.AscendBeamExecution(
        runner, SimpleNamespace(beam_sid_stage_vocab=False), {}
    )
    execution._temperatures = torch.ones(1, device=device)
    rows = torch.arange(width, dtype=torch.int32, device=device).reshape(1, width, 1)
    # Exercise row zero both as a live parent and as a fallback for padding.
    # A finite stale score must never resurrect an inactive parent.
    use_xllm = width == retained
    inactive, live = (0, 1) if use_xllm else (1, 0)
    execution.beams = BeamState(
        rows,
        torch.zeros(1, width, device=device),
        torch.zeros(1, width, 1, dtype=torch.long, device=device),
        rows[..., 0] != inactive,
    )
    suffix = PackedSuffixKV(("layer",), 1, width, 2, 2, 256, device=device, dtype=torch.bfloat16)
    # Distinguish the safe fallback row from an unwritten zero-filled slot.
    suffix.storage[..., 0, :].copy_((rows + 1).unsqueeze(-1))
    execution.suffix = suffix
    if use_xllm:
        execution._suffix_scratch = suffix.new_scratch()

    k = width if use_xllm else 2
    scores = torch.full((width, k), -torch.inf)
    scores[inactive, 0] = 0.0
    scores[-1, :2] = torch.tensor([-1.0, -2.0])
    scores[live, 0] = -3.0
    candidates = SimpleNamespace(
        token_ids=torch.arange(width * k, dtype=torch.int32, device=device).reshape(width, k),
        logprobs=scores.to(device),
        valid_mask=torch.isfinite(scores).to(device),
    )
    monkeypatch.setattr(
        beam_runner, "select_unconstrained_candidates", Mock(return_value=candidates)
    )
    if use_xllm:
        # Inject malformed physical slots at the op boundary. Exercise the
        # real xLLM validity checks and the runner's logical-to-physical map.
        raw = torch.full((width,), -1, dtype=torch.int32)
        raw[:9] = torch.tensor([width - 1, width - 1, 1, -1, width, 0, 1, 1, 1])
        native_scores = torch.full((width,), -torch.inf)
        native_scores[:8] = torch.tensor([-1, -2, -3, -4, -5, -6, torch.inf, torch.nan])
        result = (
            None,
            raw.to(device),
            native_scores.to(device),
            torch.zeros_like(raw, device=device),
            torch.ones(1, width, 2, dtype=torch.int32, device=device),
        )
        ops = SimpleNamespace(beam_search_group=Mock(return_value=result))
        monkeypatch.setattr(xllm_beam, "require_ops", lambda name: ops)

    metadata = SimpleNamespace(
        session_id="session",
        dispatch_id=1,
        stage_index=1,
        decode_step=0,
        beam_params=SimpleNamespace(max_tokens=3),
        output_device_state=None,
        owner_generation=1,
        is_last_stage=False,
        kind=GRStageKind.DECODE,
        output_options=SimpleNamespace(include_parent_beam_indices=True),
    )
    view = SimpleNamespace(
        batch_size=1,
        request_ids=("request",),
        candidate_top_k=k,
        input_width=width,
        output_width=retained,
    )
    execution.pending = metadata, view, candidates.logprobs, use_xllm
    execution.sample()

    expected = torch.tensor([[width - 1, width - 1, live] + [0] * (retained - 3)])
    reorder.assert_called_once()
    assert torch.equal(reorder.call_args.args[0].cpu(), expected)
    state = execution.beams
    assert torch.equal(state.parent_history[..., -1].cpu(), expected)
    scores = torch.tensor([[-1.0, -2.0, -3.0] + [-torch.inf] * (retained - 3)])
    assert torch.equal(state.scores.cpu(), scores)
    assert torch.equal(state.valid_mask.cpu(), torch.isfinite(scores))
    assert not state.sequences[:, 3:].any()
    cache = execution.suffix.storage.cpu()
    assert (cache[..., 0, :] == (expected + 1).reshape(1, retained, 1, 1)).all()
    assert not cache[..., 1, :].any()
