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


def _memory_execution(
    groups: int, linear: int, heads: int, dim: int, width: int = 128, steps: int = 2
) -> AscendBeamExecution:
    text = SimpleNamespace(
        num_hidden_layers=groups * (linear + 1),
        layer_types=(["linear_attention"] * linear + ["full_attention"]) * groups,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=heads,
        linear_num_value_heads=2 * heads,
        linear_key_head_dim=dim,
        linear_value_head_dim=dim,
        linear_conv_kernel_dim=4,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text, dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=10240),
    )
    gr = SimpleNamespace(
        beam_sid_stage_vocab=False,
        beam_max_width=width,
        beam_max_decode_steps=steps + 1,
        deployment=SimpleNamespace(beam_batch_sizes=(1, 4)),
    )
    return AscendBeamExecution(SimpleNamespace(vllm_config=config), gr, {})


def test_hybrid_memory_uses_text_geometry_and_one_prompt() -> None:
    execution = _memory_execution(groups=10, linear=3, heads=16, dim=128)
    gr = execution.gr_config
    kv = 2 * 10 * 2 * 2 * 256 * 2
    conv = 30 * 3 * 8192 * 2
    ssm = 30 * 32 * 128 * 128 * torch.bfloat16.itemsize
    assert execution.suffix_memory_bytes() == 2 * 128 * (kv + conv + ssm)

    # Prefill-only state is already live during candidate selection warmup.
    gr.beam_max_decode_steps = 1
    assert execution.suffix_memory_bytes() == 0

    # A deployment admitting a third Decode must still budget full CANN state.
    execution.runner.model = SimpleNamespace(delta_decode=Mock())
    gr.beam_max_decode_steps = 4
    assert execution.suffix_memory_bytes() == 2 * 128 * (3 * kv // 2 + conv + ssm)

    # Graph reservation already includes graph-owned GDN and suffix tensors.
    gr.beam_max_decode_steps = 3
    execution.runner.graph_manager = SimpleNamespace(
        owns_gdn_state=True, input_widths=(128, 128), reset_session=Mock()
    )
    assert execution.suffix_memory_bytes() == 128 * kv
    execution.runner.graph_manager = None

    # Ordinary decoders retain their configured batch size and all KV layers.
    execution.runner.vllm_config.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(num_hidden_layers=8, num_key_value_heads=4, head_dim=128),
        dtype=torch.float16,
    )
    assert execution.suffix_memory_bytes() == 4 * 8 * (4 * 128) * 4 * 2 * 128 * 2


@pytest.mark.parametrize("width", [1, 128])  # type: ignore[misc]
@pytest.mark.parametrize("steps", [1, 2])  # type: ignore[misc]
def test_eager_delta_budget_tracks_retained_storage(width: int, steps: int) -> None:
    execution = _memory_execution(groups=1, linear=2, heads=2, dim=64, width=width, steps=steps)
    execution.runner.model = SimpleNamespace(delta_decode=Mock())

    # Match the storage kept by the actual strided Q/K split, including width 1.
    qk = torch.empty(width, 4, 64, dtype=torch.bfloat16)
    key = qk.chunk(2, dim=1)[1].contiguous()
    prompt = torch.empty(1, 4, 64, 64, dtype=torch.bfloat16)
    update = torch.empty(width, 4, 64, dtype=torch.float32)
    decay = torch.empty(width, 4, dtype=torch.float32)
    record = sum(t.untyped_storage().nbytes() for t in (prompt, key, update, decay))
    history = torch.empty(width, 3, 512, dtype=torch.bfloat16)
    bank = PackedSuffixKV(("layer",), 1, width, 2, steps, 256, device="cpu", dtype=torch.bfloat16)
    kv = bank.storage.nbytes
    if steps == 2:
        kv += bank.new_scratch().nbytes
    # Two live layers plus one private gather destination, with no extra clone.
    assert execution.suffix_memory_bytes() == 2 * record + 3 * history.nbytes + kv


def test_gdn_parents_follow_beam_decisions_until_release(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    reorder = Mock()
    requests = {"request": SimpleNamespace(block_ids=(0,))}
    runner = SimpleNamespace(
        model=SimpleNamespace(
            reorder_gdn_state=reorder, clear_gdn_state=lambda: events.append("clear")
        ),
        synchronize=lambda: events.append("fence"),
        device=torch.device("cpu"),
        kv_cache=SimpleNamespace(block_size=128, apply_scheduler_updates=Mock()),
        prepare_inputs=Mock(return_value=(requests, None)),
        _forward=Mock(return_value=torch.ones(128, 128)),
        candidate_workspace=None,
        beam_workspace=None,
    )
    gr = SimpleNamespace(beam_sid_stage_vocab=False, npu_xllm_beam_decision=True)
    execution = AscendBeamExecution(runner, gr, {})
    execution.request_ids = tuple(requests)
    view = SimpleNamespace(
        batch_size=1,
        request_ids=execution.request_ids,
        num_prompt_tokens_by_request=(128,),
        candidate_top_k=128,
        output_width=128,
        input_width=1,
    )
    metadata = SimpleNamespace(
        session_id="session",
        dispatch_id=1,
        stage_index=0,
        owner_generation=1,
        beam_params=SimpleNamespace(
            max_tokens=3,
            beam_width=128,
            temperature=1.0,
            dynamic_beam_widths=None,
            per_parent_beam_widths=None,
        ),
        output_device_state=None,
        is_last_stage=False,
        user_kv_managed=False,
        kind=GRStageKind.PREFILL,
        output_options=SimpleNamespace(include_parent_beam_indices=False, num_return_sequences=128),
    )
    execution._prepare_session_inputs(metadata, view)
    execution._prepare_prefix_table(view.request_ids, ((0,),), torch.tensor([[0]]))
    execution.pending = metadata, view, torch.arange(128, dtype=torch.float32)[None], False
    execution.sample()
    assert reorder.call_args.args[0].tolist() == [[0] * 128]
    assert reorder.call_args.kwargs == {"step": 0, "decode_steps": 2}

    # Only admission sees an NPU. The xLLM decision still needs CPU gather scratch.
    runner.device = SimpleNamespace(type="npu")
    metadata.kind = GRStageKind.DECODE
    metadata.decode_step = 0
    metadata.stage_index = 1
    view.input_width = 128
    suffix = PackedSuffixKV(("layer",), 1, 128, 2, 2, 256, device="cpu", dtype=torch.bfloat16)
    execution.suffix = suffix
    logits, use_xllm = execution._decode(object(), metadata, view)
    assert use_xllm and execution._suffix_scratch is not None

    # Repeated winners and invalid slots must map to identical GDN and KV rows.
    suffix.storage[:, :, :, 7].fill_(42)
    execution.beams.valid_mask[0, -1] = False
    parents = torch.full((1, 128), 7, dtype=torch.int32)
    parents[0, -1] = -1
    decision = BeamDecision(execution.beams, parents, torch.zeros_like(parents))
    monkeypatch.setattr(beam_runner, "select_xllm_beams", Mock(return_value=decision))
    execution.pending = metadata, view, logits, use_xllm
    execution.sample()
    assert reorder.call_args.kwargs == {"step": 1, "decode_steps": 2}
    assert reorder.call_args.args[0].tolist() == [[7] * 127 + [0]]
    assert torch.all(suffix.storage[:, :, :, :-1] == 42)
    assert not suffix.storage[:, :, :, -1].any()

    metadata.is_last_stage = True
    metadata.decode_step = 1
    metadata.stage_index = 2
    monkeypatch.setattr(execution, "_terminal", Mock(return_value="terminal"))
    execution.pending = metadata, view, logits, use_xllm
    assert execution.sample() == "terminal"
    execution._release()
    assert reorder.call_count == 2
    assert events == ["fence", "clear"]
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
