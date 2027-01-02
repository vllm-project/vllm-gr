# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.constraints.test_table import make_table
from vllm_gr.constraints.loader import _upload_cuda_backend
from vllm_gr.ops.cuda.beam_state import ERROR_INVALID_CANDIDATE
from vllm_gr.v1.beam.attention_context import BeamAttentionContext
from vllm_gr.v1.beam.dispatch import GR_WORKER_RESULT_ATTR
from vllm_gr.v1.beam.iid_options import IIDSamplingOptions
from vllm_gr.v1.worker.cuda import gpu_beam_stage_runner as stages
from vllm_gr.v1.worker.cuda.beam_final_output import _PayloadLayout
from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
from vllm_gr.v1.worker.cuda.gpu_dynamic_beam import GPUDynamicBeam
from vllm_gr.v1.worker.cuda.gpu_iid_sampling import GPUIIDSampling

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class _StageOwner(SimpleNamespace):
    """GPUDynamicBeam holds a weak reference to its owner."""


def _make_owner(batch: int) -> _StageOwner:
    device = torch.device("cpu")
    backend, _ = _upload_cuda_backend(make_table(), device=device, max_top_k=4, max_rows=16)
    backend.mark_ready()
    context = BeamAttentionContext(batch, 4, 1, 3, 8, 1, device, torch.float16)
    state = BeamSearchState(context.decision, beam_width=4, max_new_tokens=3)
    return _StageOwner(
        backend=backend,
        bindings=(None,) * batch,
        beam=SimpleNamespace(state=state, session=SimpleNamespace(context=context)),
    )


def test_iid_repeated_leaves_avoid_terminal_scalar_read(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = _make_owner(2)
    state = owner.beam.state
    sampler = GPUIIDSampling(owner)
    options = IIDSamplingOptions(num_samples=4, temperature=1.0, top_k=0, top_p=1.0, seed=42)
    sampler.start(options, (0, 0))

    # Each history follows a different legal path, with all four draws at one leaf.
    paths = torch.tensor([[1, 2, 1], [3, 5, 4]])
    logits = torch.full((3, 2, 6), -torch.inf)
    logits.scatter_(2, paths.T.unsqueeze(-1), 0.0)
    for step in (0, 1):
        sampler.sample(logits[step], step, options.temperature)
    assert sampler.widths == [1, 1]

    state.input_ids[:, 1:].fill_(-1)
    state.sequence[:, 1:].fill_(-1)
    layout = _PayloadLayout.create(width=4, steps=3, batch_size=2)
    output = SimpleNamespace(
        options=SimpleNamespace(num_return_sequences=4),
        layout=layout,
        device=torch.full((layout.size,), -1, dtype=torch.int32),
    )
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", lambda *args: pytest.fail("terminal scalar read"))
        patch.setattr(GPUDynamicBeam, "pack_final", lambda *args: pytest.fail("Beam ranking"))
        sampler.sample(logits[2], 2, options.temperature)
        sampler.pack_final(output)

    assert sampler.counts.tolist() == [4, 4]
    assert sampler.columns.tolist() == [0, 0]
    assert state.num_active_beams.tolist() == [1, 1]
    assert state.input_ids.tolist() == [[1, 0, 0, 0], [4, 0, 0, 0]]
    assert not state.sequence[:, 1:].any()
    assert sampler.state.sequence is not None and sampler.state.scores is not None
    assert sampler.state.sequence.tolist() == paths[:, None, :].expand(-1, 4, -1).tolist()
    assert sampler.state.scores.tolist() == [[0.0] * 4] * 2
    members = output.device[3:].view(2, layout.member_stride)
    assert members[:, 0].tolist() == [4, 4]
    rows = members[:, 1:].view(2, 4, layout.row_stride)
    assert rows[:, :, :3].tolist() == paths[:, None, :].expand(-1, 4, -1).tolist()
    assert rows[:, :, 3:].tolist() == [[[0, 0, 0, 0, 3, 2, -1]] * 4] * 2

    output.options.num_return_sequences = 3
    with pytest.raises(RuntimeError, match="IID result width"):
        sampler.pack_final(output)


@pytest.mark.parametrize(("batch", "expected_index"), [(1, 0), (2, None)])  # type: ignore[misc]
def test_iid_device_error_reports_only_known_index(batch: int, expected_index: int | None) -> None:
    owner = _make_owner(batch)
    state = owner.beam.state
    sampler = GPUIIDSampling(owner)
    sampler.start(IIDSamplingOptions(4, 1.0, 0, 1.0, 43), (0,) * batch)
    logits = torch.zeros(batch, 6)
    logits[-1].fill_(-torch.inf)
    sampler.sample(logits, 0, 1.0)
    assert state.error_code.tolist() == [0] * (batch - 1) + [ERROR_INVALID_CANDIDATE]

    # The entire batch shares one control row and the first request's binding.
    control = [
        int(state.num_generated_tokens.amax()),
        int(stages._batch_finished(state.is_finished, state.error_code)),
        int(state.error_code.amax()),
    ]
    bindings = tuple(
        stages.BeamRequestBinding("session", i, f"req-{i}", i, i, i) for i in range(batch)
    )
    transport = Mock(bindings=bindings)
    transport.final_output.failure.side_effect = lambda _, result: result
    metadata = Mock(session_id="session", dispatch_id=0, stage_index=0, owner_generation=0)
    entry = stages.BeamDispatchEntry(bindings[0], metadata, 0, batch)
    execution = stages.BeamDispatchExecution((entry,), batch)
    receipt = stages.AsyncGPUBeamOutput(transport, execution, slot=0, terminal_payload=False)
    output = receipt._convert([control], final_ready=False)
    failure = getattr(output, GR_WORKER_RESULT_ATTR)["session"].terminal_result.failure
    assert failure.code == "beam_device_error"
    assert failure.item_index == expected_index


def test_iid_bad_rows_recover_independently_per_member() -> None:
    owner = _make_owner(4)
    state = owner.beam.state
    sampler = GPUIIDSampling(owner)
    options = IIDSamplingOptions(num_samples=4, temperature=1.0, top_k=0, top_p=1.0, seed=42)
    sampler.start(options, (0,) * 4)

    # The catalog allows only 1 and 3. Only the second user has a valid distribution.
    logits = torch.full((4, 6), -torch.inf)
    logits[:, 1] = torch.tensor([0.0, -torch.inf, 0.0, -torch.inf])
    logits[:, 3] = torch.tensor([torch.nan, 0.0, torch.inf, -torch.inf])
    sampler.sample(logits, 0, options.temperature)
    invalid = ERROR_INVALID_CANDIDATE
    assert state.error_code.tolist() == [invalid, 0, invalid, invalid]
    assert state.input_ids[:, 0].tolist() == [1, 3, 1, 1]
    assert sampler.counts.tolist() == [4, 4, 4, 4]
    assert sampler.scores.isfinite().all()

    # A queued Decode can run before the error receipt. Recovery follows legal
    # edges and the later healthy logits must not clear earlier member errors.
    logits.fill_(-torch.inf)
    logits[:, [2, 5]] = 0.0
    sampler.sample(logits, 1, options.temperature)
    assert state.sequence[:, 0, :2].tolist() == [[1, 2], [3, 5], [1, 2], [1, 2]]
    assert state.error_code.tolist() == [invalid, 0, invalid, invalid]
    assert sampler.counts.tolist() == [4, 4, 4, 4]
