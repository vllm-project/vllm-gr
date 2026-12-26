# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host checks for hybrid Beam state ownership and parent selection."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.platforms.npu import beam_runner
from vllm_gr.platforms.npu.beam_runner import AscendBeamExecution
from vllm_gr.platforms.npu.beam_state import PackedSuffixKV
from vllm_gr.platforms.npu.ops.xllm_beam import BeamDecision
from vllm_gr.v1.beam.dispatch import GRStageKind

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_hybrid_memory_uses_text_geometry_and_one_prompt() -> None:
    text = SimpleNamespace(
        num_hidden_layers=40,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text, dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=10240),
    )
    gr = SimpleNamespace(
        beam_sid_stage_vocab=False,
        beam_max_width=128,
        beam_max_decode_steps=3,
        deployment=SimpleNamespace(beam_batch_sizes=(1, 4)),
    )
    execution = AscendBeamExecution(SimpleNamespace(vllm_config=config), gr, {})
    kv = 2 * 10 * 2 * 2 * 256 * 2
    conv = 30 * 3 * 8192 * 2
    ssm = 30 * 32 * 128 * 128 * torch.bfloat16.itemsize
    assert execution.suffix_memory_bytes() == 2 * 128 * (kv + conv + ssm)

    # Graph reservation already includes graph-owned GDN and suffix tensors.
    execution.runner.graph_manager = SimpleNamespace(owns_gdn_state=True, reset_session=Mock())
    assert execution.suffix_memory_bytes() == 128 * kv
    execution.runner.graph_manager = None

    # Ordinary decoders retain their configured batch size and all KV layers.
    config.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(num_hidden_layers=8, num_key_value_heads=4, head_dim=128),
        dtype=torch.float16,
    )
    assert execution.suffix_memory_bytes() == 4 * 8 * (4 * 128) * 4 * 2 * 128 * 2


def test_gdn_parents_follow_beam_decisions_until_release(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str | list[list[int]]] = []
    runner = SimpleNamespace(
        model=SimpleNamespace(
            reorder_gdn_state=lambda ids: events.append(ids.tolist()),
            clear_gdn_state=lambda: events.append("clear"),
        ),
        requests={"request": object()},
        synchronize=lambda: events.append("fence"),
        graph_manager=None,
        candidate_workspace=None,
        beam_workspace=None,
    )
    execution = AscendBeamExecution(runner, SimpleNamespace(beam_sid_stage_vocab=False), {})
    execution.request_ids = ("request",)
    execution._temperatures = torch.ones(1)
    view = SimpleNamespace(
        batch_size=1,
        request_ids=execution.request_ids,
        candidate_top_k=3,
        output_width=3,
        input_width=1,
    )
    metadata = SimpleNamespace(
        session_id="session",
        dispatch_id=1,
        stage_index=0,
        output_device_state=None,
        owner_generation=1,
        is_last_stage=False,
        kind=GRStageKind.PREFILL,
        output_options=SimpleNamespace(include_parent_beam_indices=False),
    )
    execution.pending = metadata, view, torch.tensor([[3.0, 2.0, 1.0]]), False
    execution.sample()
    assert events == [[[0, 0, 0]]]

    # A grouped decision may repeat a parent and leave an invalid slot.
    # Both Beam suffix and GDN state must use the same safe row indices.
    suffix = PackedSuffixKV(("layer",), 1, 3, 2, 2, 256, device="cpu", dtype=torch.bfloat16)
    suffix.storage[:, :, :, 1].fill_(7)
    execution.suffix = suffix
    execution._suffix_scratch = suffix.new_scratch()
    execution.beams.valid_mask[0, 2] = False
    decision = BeamDecision(execution.beams, torch.tensor([[1, 1, -1]]), torch.tensor([[0, 2, 3]]))
    monkeypatch.setattr(beam_runner, "select_xllm_beams", Mock(return_value=decision))
    metadata.kind = GRStageKind.DECODE
    metadata.decode_step = 0
    metadata.stage_index = 1
    view.input_width = 3
    execution.pending = metadata, view, torch.ones(3, 3), True
    execution.sample()
    assert events[-1] == [[1, 1, 0]]
    assert torch.all(suffix.storage[:, :, :, :2] == 7)
    assert torch.all(suffix.storage[:, :, :, 2] == 0)

    metadata.is_last_stage = True
    monkeypatch.setattr(execution, "_terminal", Mock(return_value="terminal"))
    execution.pending = metadata, view, torch.ones(3, 3), True
    assert execution.sample() == "terminal"
    execution._release()
    assert events == [[[0, 0, 0]], [[1, 1, 0]], "fence", "clear"]
    assert not runner.requests


def test_gdn_rejects_batched_prompts_before_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    model = SimpleNamespace(reorder_gdn_state=Mock(), clear_gdn_state=Mock())
    runner = SimpleNamespace(model=model, requests={}, synchronize=Mock(), execute_step=Mock())
    execution = AscendBeamExecution(runner, SimpleNamespace(beam_sid_stage_vocab=False), {})
    metadata = SimpleNamespace(kind=GRStageKind.PREFILL, owner_generation=1)
    view = SimpleNamespace(batch_size=2, request_ids=("a", "b"))
    monkeypatch.setattr(beam_runner, "validate_dispatch_session", Mock(return_value=object()))
    monkeypatch.setattr(beam_runner, "validate_dispatch_step", Mock(return_value=(metadata,)))
    monkeypatch.setattr(
        beam_runner.BeamBatchExecutionView, "from_stage_metadata", Mock(return_value=view)
    )
    with pytest.raises(ValueError, match="single request"):
        execution.execute(object())
    runner.execute_step.assert_not_called()
    execution.close()
    model.clear_gdn_state.assert_called_once_with()


def test_beam128_xllm_selection_reserves_torch_gather_scratch() -> None:
    # Only the admission decision sees an NPU. Storage and indexing stay on CPU.
    requests = {"r": SimpleNamespace(block_ids=(0,))}
    runner = SimpleNamespace(
        model=SimpleNamespace(reorder_gdn_state=Mock(), clear_gdn_state=Mock()),
        device=SimpleNamespace(type="npu"),
        kv_cache=SimpleNamespace(block_size=128, apply_scheduler_updates=Mock()),
        prepare_inputs=Mock(return_value=(requests, None)),
        _forward=Mock(),
    )
    gr = SimpleNamespace(beam_sid_stage_vocab=False, npu_xllm_beam_decision=True)
    execution = AscendBeamExecution(runner, gr, {})
    execution.beams = SimpleNamespace(width=128, latest_token_ids=torch.arange(128))
    execution._prefix_lens = torch.tensor([128], dtype=torch.int32)
    execution._decode_positions = (torch.full((128,), 128),)
    execution._prompt_block_rows = ((0,),)
    execution._decode_block_table = torch.tensor([[0]], dtype=torch.int32)
    suffix = PackedSuffixKV(("layer",), 1, 128, 2, 2, 256, device="cpu", dtype=torch.bfloat16)
    execution.suffix = suffix
    metadata = SimpleNamespace(
        beam_params=SimpleNamespace(dynamic_beam_widths=None, per_parent_beam_widths=None),
        output_options=SimpleNamespace(num_return_sequences=128),
        decode_step=0,
        stage_index=1,
        is_last_stage=False,
        user_kv_managed=False,
    )
    view = SimpleNamespace(
        request_ids=("r",),
        batch_size=1,
        input_width=128,
        output_width=128,
        candidate_top_k=128,
        num_prompt_tokens_by_request=(128,),
    )
    _, use_xllm = execution._decode(object(), metadata, view)
    assert use_xllm
    assert execution._suffix_scratch is not None
    suffix.storage[:, :, :, 7].fill_(42)
    parents = torch.full((1, 128), 7, dtype=torch.int32)
    execution._reorder_suffix(view, BeamDecision(execution.beams, parents), 0)
    assert torch.all(suffix.storage == 42)
