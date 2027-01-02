# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""FP32 output and full-window semantics for the Ascend Qwen3.5 Dense runner."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ascend.test_candidates import _fused_candidate_set_op, _table
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.platforms.npu.candidates import AscendConstraintBackend
from vllm_gr.platforms.npu.qwen35.projection import (
    Qwen35WindowProjection,
    use_fp32_head,
)

pytestmark = [pytest.mark.cpu_test]


def _backend(
    roots: list[list[tuple[int, int, int]]], size: int, rows: int, top_k: int
) -> AscendConstraintBackend:
    backend = AscendConstraintBackend(
        _table(roots, vocab_size=size),
        device=torch.device("cpu"),
        max_rows=rows,
        max_top_k=top_k,
        op=_fused_candidate_set_op,
    )
    backend.prepare_stage_vocab(True)
    assert (backend.stage_vocab is not None) == (size == 512)
    return backend


def _model(size: int) -> SimpleNamespace:
    return SimpleNamespace(
        lm_head=torch.nn.Linear(2, size, bias=False, dtype=torch.bfloat16),
        logits_processor=SimpleNamespace(logits_as_input=False, scale=1.0, soft_cap=None),
    )


@pytest.mark.l1  # type: ignore[misc]
def test_fp32_head_preserves_low_bits_and_live_weights() -> None:
    model = _model(64)
    with torch.no_grad():
        model.lm_head.weight[:2].copy_(torch.tensor([[1.0, 0.0], [1.0, 2**-10]]))
    projection = Qwen35WindowProjection(model, 62, None)
    hidden = torch.ones((1, 2), dtype=torch.bfloat16)
    result = projection.compute_logits(hidden)
    assert result.shape == (1, 62) and result.dtype == torch.float32
    assert result[0, 1] > result[0, 0]
    assert result[0, 1].bfloat16() == result[0, 0].bfloat16()
    with torch.no_grad():
        model.lm_head.weight[1].zero_()
    assert projection.compute_logits(hidden)[0, 1] == 0


@pytest.mark.parametrize("size", [64, 512])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_sparse_multiroot_window_normalizes_before_cross_parent_merge(size: int) -> None:
    # A hole in the projected domain can change the best parent even if each parent
    # has just one legal next ID. The other root also contributes to the window.
    roots = [[(12, 17, 19), (13, 18, 20)], [(11, 22, 23)]]
    backend = _backend(roots, size, rows=4, top_k=3)
    projection = Qwen35WindowProjection(_model(size), size, backend)
    assert (projection.start, projection.end) == (11, 24)
    prefixes = torch.tensor([[12, 0, 0], [13, 0, 0], [11, 0, 0]], dtype=torch.int32)
    metadata = ConstraintMetadata(prefixes, torch.tensor([0.0, 1.0, 2.0]), 1, 3)
    logits = torch.zeros((3, 13))
    logits[0, 16 - 11] = 6.0  # Highest logit, illegal for all three parents.
    logits[2, 22 - 11] = 2.0
    selected = projection.select_for_rows(logits, metadata, (0, 0, 1))
    assert selected.valid_mask.tolist() == [[True, False, False]] * 3
    assert selected.token_ids[:, 0].tolist() == [17, 18, 22]
    expected = (logits.double() / torch.tensor([[1.0], [1.0], [2.0]])).log_softmax(-1)
    target = expected[torch.arange(3), torch.tensor([6, 7, 11])]
    torch.testing.assert_close(selected.logprobs[:, 0].double(), target, rtol=0, atol=1e-6)
    assert selected.logprobs[1, 0] > selected.logprobs[0, 0]
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
def test_low_temperature_preserves_parent_ranking() -> None:
    backend = _backend([[(11, 12, 11)]], 64, rows=2, top_k=1)
    projection = Qwen35WindowProjection(_model(64), 64, backend)
    prefixes = torch.zeros((2, 3), dtype=torch.int32)
    metadata = ConstraintMetadata(prefixes, torch.tensor([0.01]), 0, 1)
    logits = torch.tensor([[8.0, 8.0], [16.0, 16.0]])
    parents = torch.tensor([-0.7, -0.70003])
    expected = (logits.double() / 0.01).log_softmax(-1)[:, 0]
    selected = projection.select_for_rows(logits, metadata, (0, 0))
    scores = selected.logprobs[:, 0]
    torch.testing.assert_close(scores.double(), expected, rtol=0, atol=1e-6)
    assert (parents + scores).argmax() == (parents.double() + expected).argmax() == 0
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
def test_nonfinite_windows_preserve_scorer_signals() -> None:
    backend = _backend([[(11, 12, 11)]], 64, rows=3, top_k=1)
    projection = Qwen35WindowProjection(_model(64), 64, backend)
    metadata = ConstraintMetadata(torch.zeros((3, 3), dtype=torch.int32), torch.ones(1), 0, 1)
    logits = torch.tensor([[1.0, torch.nan], [1.0, torch.inf], [-torch.inf, -torch.inf]])
    scores = projection.select_for_rows(logits, metadata, (0, 0, 0)).logprobs
    assert scores[:2].isnan().all() and scores[2].isneginf().all()
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
def test_default_and_other_models_do_not_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.qwen35 import projection

    model = SimpleNamespace(
        head_dtype=torch.bfloat16, hf_config=SimpleNamespace(head_dtype="float32")
    )
    config = SimpleNamespace(model_config=model)
    assert not use_fp32_head(config)
    monkeypatch.setattr(projection, "is_qwen35_hybrid", lambda _: True)
    assert use_fp32_head(config)
    model.hf_config.head_dtype = torch.float32
    assert use_fp32_head(config)
    model.hf_config.head_dtype = "bfloat16"
    assert not use_fp32_head(config)
    assert not use_fp32_head(SimpleNamespace())
    for dtype in (torch.float32, torch.bfloat16):
        assert not use_fp32_head(SimpleNamespace(model_config=SimpleNamespace(head_dtype=dtype)))


@pytest.mark.parametrize("size", [64, 512])  # type: ignore[misc]
@pytest.mark.l2  # type: ignore[misc]
def test_fp32_profile_covers_wider_reload_without_changing_table(
    size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.ops import warmup
    from vllm_gr.platforms.npu.qwen35 import projection

    backend = _backend([[(11, 12, 13), (12, 13, 14)]], size, rows=8, top_k=4)
    active = backend.stage_vocab
    model = _model(size)
    config = SimpleNamespace(
        dtype=torch.bfloat16,
        head_dtype=torch.bfloat16,
        hf_config=SimpleNamespace(head_dtype="float32"),
        get_vocab_size=lambda: size,
    )
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        get_model=lambda: model,
        beam_execution=SimpleNamespace(gr_config=GRConfig(beam_max_width=4)),
        vllm_config=SimpleNamespace(model_config=config),
    )
    monkeypatch.setattr(projection, "is_qwen35_hybrid", lambda _: True)
    rank = Mock(wraps=backend.select_for_rows)
    score = Mock(wraps=warmup.score_selected_tokens)
    monkeypatch.setattr(backend, "select_for_rows", rank)
    monkeypatch.setattr(warmup, "score_selected_tokens", score)
    warmup._profile_constraint_selection(runner, backend)
    ranked, logits = rank.call_args.args[0], score.call_args.args[0]
    assert ranked.shape == logits.shape == (8, size)
    assert ranked.dtype == logits.dtype == torch.float32
    assert ranked.data_ptr() != logits.data_ptr()
    assert backend.stage_vocab is active and backend.token_window == (11, 4)
    backend.close()
