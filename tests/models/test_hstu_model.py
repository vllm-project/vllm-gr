# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# mypy: disable-error-code="attr-defined,no-untyped-def,no-any-return,misc,arg-type,var-annotated,union-attr,return-value,func-returns-value,no-untyped-call,operator,index,valid-type,no-redef,has-type,type-arg"
"""HSTU model preprocessing, forward dispatch, and memory-profiling contracts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture
def hstu():
    pytest.importorskip("vllm")
    from vllm_gr.models.model import hstu

    return hstu


def _config():
    from vllm_gr.models.config.hstu import HSTUConfig

    return HSTUConfig(
        task_config={
            "embedding_configs": [
                {"table_name": "item", "vocab_size": 4096, "dim": 2},
                {"table_name": "user", "vocab_size": 1024, "dim": 2},
                {"table_name": "category", "vocab_size": 128, "dim": 2},
            ]
        }
    )


def _preprocess(hstu, user_ids):
    config = _config()
    input_ids = torch.tensor([2000, 4096, 10, 11], dtype=torch.long)
    return hstu.preprocess_ranking_batch(
        input_ids,
        torch.arange(input_ids.numel()),
        [0, input_ids.numel()],
        [2],
        user_ids,
        config=config,
        context_timestamps=torch.zeros(config.contextual_seq_len, dtype=torch.long),
        device=torch.device("cpu"),
    )


class _RecordingPreprocessor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.user_embeddings: torch.Tensor | None = None

    def forward(self, item, category, actions, user_embeddings, lengths, num_targets):
        del category, actions, lengths, num_targets
        batch, width = item.shape[:2]
        self.user_embeddings = user_embeddings.detach().clone()
        return torch.zeros((batch, width + 1, 3))


class _PassthroughPositionalEncoder(torch.nn.Module):
    def forward(self, embeddings, lengths, timestamps, num_targets):
        del lengths, timestamps, num_targets
        return embeddings


def test_hstu_rejects_npu_before_reading_config(hstu, monkeypatch):
    monkeypatch.setattr(hstu, "current_platform", SimpleNamespace(device_type="npu"))
    with pytest.raises(RuntimeError, match="CUDA"):
        hstu.HSTUForCausalLM(vllm_config=SimpleNamespace())


def test_missing_user_ids_use_safe_lookup_and_mask_user_feature(hstu):
    config = _config()
    features = _preprocess(hstu, None)
    assert features.user_ids.tolist() == [0]
    assert features.has_user_ids is False

    embedding = hstu.HSTUEmbedding(config)
    rows = torch.arange(1024 * 2, dtype=torch.float32).reshape(1024, 2)
    with torch.no_grad():
        embedding._user_embedding.weight.copy_(rows)
    recorder = _RecordingPreprocessor()
    encoder = hstu.HSTUFeatureEncoder(embedding, recorder, _PassthroughPositionalEncoder())
    packed, _ = encoder(features)
    assert recorder.user_embeddings is not None
    assert recorder.user_embeddings.count_nonzero() == 0
    assert packed.shape[0] == features.token_index.numel()


def test_supplied_user_id_stays_in_use(hstu):
    config = _config()
    features = _preprocess(hstu, (1023,))
    assert features.user_ids.tolist() == [1023]
    assert features.has_user_ids is True

    embedding = hstu.HSTUEmbedding(config)
    rows = torch.arange(1024 * 2, dtype=torch.float32).reshape(1024, 2)
    with torch.no_grad():
        embedding._user_embedding.weight.copy_(rows)
    recorder = _RecordingPreprocessor()
    encoder = hstu.HSTUFeatureEncoder(embedding, recorder, _PassthroughPositionalEncoder())
    encoder(features)
    assert recorder.user_embeddings is not None
    assert torch.equal(recorder.user_embeddings, rows[1023:1024])


@pytest.mark.parametrize("user_ids", [(2000,), (-1,), (True,), (1, 2)])
def test_invalid_user_ids_are_rejected(hstu, user_ids):
    with pytest.raises(ValueError, match="HSTU"):
        _preprocess(hstu, user_ids)


def _profile_model(hstu, *, max_num_seqs, max_model_len):
    model = object.__new__(hstu.HSTUForCausalLM)
    model.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs))
    model.model_config = SimpleNamespace(max_model_len=max_model_len)
    model.config = SimpleNamespace(contextual_seq_len=1)
    return model


def _profile_metrics(qsl, num_targets):
    raw = [end - start for start, end in zip(qsl, qsl[1:], strict=False)]
    folded = [(length + count) // 2 for length, count in zip(raw, num_targets)]
    padded_work = len(raw) * (max(folded) + 1)
    packed_tokens = sum(length + 1 for length in folded)
    return raw, folded, padded_work, packed_tokens, sum(num_targets)


def _assert_legal_profile_geometry(qsl, num_targets, *, num_tokens, max_num_seqs, max_model_len):
    raw, _, _, _, _ = _profile_metrics(qsl, num_targets)
    assert qsl[0] == 0
    assert 1 <= len(raw) <= max_num_seqs
    assert len(num_targets) == len(raw)
    assert sum(raw) <= num_tokens
    for length, count in zip(raw, num_targets):
        assert 1 <= length <= max_model_len
        assert 1 <= count <= length
        assert (length - count) % 2 == 0


def test_profile_covers_multi_candidate_worst_case(hstu, monkeypatch):
    monkeypatch.setattr(hstu, "current_platform", SimpleNamespace(device_type="cuda"))
    model = _profile_model(hstu, max_num_seqs=2, max_model_len=10)
    metrics = []
    for qsl, num_targets in model._profile_ranking_geometries(10):
        _assert_legal_profile_geometry(
            qsl,
            num_targets,
            num_tokens=10,
            max_num_seqs=2,
            max_model_len=10,
        )
        metrics.append(_profile_metrics(qsl, num_targets))

    # The worst legal layout uses 9 + 1 raw tokens with every token a candidate:
    # padded work 2 * (9 + 1) = 20, 12 packed tokens and 10 candidates.
    assert max(metric[2] for metric in metrics) == 20
    assert max(metric[3] for metric in metrics) == 12
    assert max(metric[4] for metric in metrics) == 10


def test_profile_covers_padding_and_packed_token_extremes(hstu, monkeypatch):
    monkeypatch.setattr(hstu, "current_platform", SimpleNamespace(device_type="cuda"))
    model = _profile_model(hstu, max_num_seqs=10, max_model_len=10)
    metrics = []
    for qsl, num_targets in model._profile_ranking_geometries(10):
        _assert_legal_profile_geometry(
            qsl,
            num_targets,
            num_tokens=10,
            max_num_seqs=10,
            max_model_len=10,
        )
        metrics.append(_profile_metrics(qsl, num_targets))

    assert max(metric[2] for metric in metrics) == 36
    assert max(metric[3] for metric in metrics) == 20


def test_profile_respects_model_length_and_token_budget(hstu, monkeypatch):
    monkeypatch.setattr(hstu, "current_platform", SimpleNamespace(device_type="cuda"))
    model = _profile_model(hstu, max_num_seqs=4, max_model_len=5)
    for qsl, num_targets in model._profile_ranking_geometries(40):
        _assert_legal_profile_geometry(
            qsl,
            num_targets,
            num_tokens=40,
            max_num_seqs=4,
            max_model_len=5,
        )


@pytest.mark.parametrize("dummy_kind", ["memory_profile", "capture", "jit_warmup"])
def test_forward_keeps_profiling_path_without_ranking_batch(hstu, monkeypatch, dummy_kind):
    if dummy_kind == "memory_profile":
        forward_context = SimpleNamespace(attn_metadata=None)
    elif dummy_kind == "capture":
        forward_context = SimpleNamespace(
            attn_metadata=object(),
            is_padding=torch.ones(2, dtype=torch.bool),
        )
    else:
        forward_context = SimpleNamespace(
            attn_metadata=object(),
            is_padding=torch.zeros(2, dtype=torch.bool),
        )
    monkeypatch.setattr(hstu, "get_forward_context", lambda: forward_context)
    model = object.__new__(hstu.HSTUForCausalLM)
    expected = torch.zeros((2, 1))
    profile = Mock(return_value=expected)
    model._profile_ranking_forward = profile
    input_ids = torch.zeros(2, dtype=torch.long)
    positions = torch.arange(2)
    kwargs = {"hstu_synthetic": True} if dummy_kind == "jit_warmup" else {}
    assert model.forward(input_ids, positions, **kwargs) is expected
    profile.assert_called_once_with(input_ids, positions)


@pytest.mark.parametrize("kwargs", [{}, {"hstu_synthetic": False}], ids=["omitted", "false"])
def test_forward_requires_ranking_batch_for_real_requests(hstu, monkeypatch, kwargs):
    forward_context = SimpleNamespace(
        attn_metadata=object(),
        is_padding=torch.zeros(2, dtype=torch.bool),
    )
    monkeypatch.setattr(hstu, "get_forward_context", lambda: forward_context)
    model = object.__new__(hstu.HSTUForCausalLM)
    model._profile_ranking_forward = Mock()

    with pytest.raises(ValueError, match="ranking_batch"):
        model.forward(torch.zeros(2, dtype=torch.long), torch.arange(2), **kwargs)
    model._profile_ranking_forward.assert_not_called()


@pytest.mark.parametrize(
    "req_id, registered, in_warmup, expected",
    [
        ("_v2_mixed_warmup_decode_", True, True, True),
        ("_v2_mixed_warmup_prefill_0_", True, True, True),
        ("_context_warmup_0_", True, True, True),
        ("_warmup_0_", True, True, True),
        ("_v2_mixed_warmup_decode_", True, False, False),
        ("_v2_mixed_warmup_prefill_0_", True, False, False),
        ("_context_warmup_0_", True, False, False),
        ("_warmup_0_", True, False, False),
        ("req_0_0123456789abcdef", False, False, True),
        ("req_0_0123456789abcdef", True, False, False),
        ("real-request", True, False, False),
    ],
)
def test_ranking_model_state_classifies_synthetic_inputs(
    hstu, req_id, registered, in_warmup, expected
):
    state_cls = hstu.HSTUForCausalLM.get_model_state_cls()
    state = object.__new__(state_cls)
    state.rope_state = None
    input_batch = SimpleNamespace(req_ids=[req_id])
    req_states = SimpleNamespace(req_id_to_index={req_id: 0} if registered else {})

    token = hstu._in_hstu_warmup.set(in_warmup)
    try:
        inputs = state.prepare_inputs(input_batch, req_states)
    finally:
        hstu._in_hstu_warmup.reset(token)
    assert inputs["hstu_synthetic"] is expected
    if not expected:
        model = Mock()
        with pytest.raises(ValueError, match="requires ranking_batch"):
            hstu.HSTUForCausalLM.forward(model, None, None, ranking_batch=None, **inputs)
        model._profile_ranking_forward.assert_not_called()


def test_ranking_model_state_skips_text_sampler_warmup(hstu):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states import resolve_model_state_cls

    model = object.__new__(hstu.HSTUForCausalLM)
    state_cls = resolve_model_state_cls(None, model)
    assert state_cls is hstu.HSTUForCausalLM.get_model_state_cls()
    assert state_cls.supports_prompt_embeds is False
    state = object.__new__(state_cls)

    sampler = Mock()
    hidden_states = torch.zeros(4, 1)
    assert state.dummy_sampler_run(sampler, hidden_states) is True

    # The production warmup helper must return before compute_logits or the
    # text sampler receives a single-column ranking score tensor.
    warmup_model = Mock()
    runner = SimpleNamespace(sampler=sampler, model_state=state, model=warmup_model)
    GPUModelRunner._dummy_sampler_run(runner, hidden_states)
    warmup_model.compute_logits.assert_not_called()
    sampler.assert_not_called()


def test_ranking_model_state_rejects_prompt_embeds(hstu):
    from vllm.v1.worker.gpu.model_states import init_model_state

    model = object.__new__(hstu.HSTUForCausalLM)
    config = SimpleNamespace(model_config=SimpleNamespace(enable_prompt_embeds=True))
    with pytest.raises(ValueError, match="enable-prompt-embeds"):
        init_model_state(config, model, encoder_cache=None, device=torch.device("cpu"))


@pytest.mark.parametrize(
    "candidate_num", [[], [0], [-1], [2, 0], [1.5], [True], [None], ["1"], [2, "1"]]
)
def test_preprocess_requires_positive_candidate_counts(hstu, candidate_num):
    config = _config()
    input_ids = torch.tensor([2000, 4096, 10, 11], dtype=torch.long)
    with pytest.raises(ValueError, match="candidate_num"):
        hstu.preprocess_ranking_batch(
            input_ids,
            torch.arange(input_ids.numel()),
            [0, input_ids.numel()],
            candidate_num,
            None,
            config=config,
            context_timestamps=torch.zeros(config.contextual_seq_len, dtype=torch.long),
            device=torch.device("cpu"),
        )
