# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# mypy: disable-error-code="attr-defined,no-untyped-def,no-any-return,misc,arg-type,var-annotated,union-attr,return-value,func-returns-value,no-untyped-call,operator,index,valid-type,no-redef,has-type,type-arg"
"""Exercise HSTU loading and input assembly without creating a distributed group."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_gr.models.config.hstu import HSTUConfig

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def hstu():
    pytest.importorskip("vllm")
    from vllm_gr.models.model import hstu

    return hstu


def _model(hstu):
    model = hstu.HSTUForCausalLM.__new__(hstu.HSTUForCausalLM)
    nn.Module.__init__(model)
    model.config = HSTUConfig(
        task_config={
            "embedding_configs": [
                {"table_name": name, "vocab_size": size, "dim": 2}
                for name, size in (("item", 10), ("user", 4), ("category", 3))
            ]
        }
    )
    model.fc = nn.Linear(2, 3, bias=False)
    model.register_buffer("mask", torch.zeros(2))
    return model


@pytest.mark.l1
def test_default_buffer_and_unknown(hstu, monkeypatch):
    model = _model(hstu)
    monkeypatch.setattr(hstu, "get_tensor_model_parallel_world_size", lambda: 1)
    warn = Mock()
    monkeypatch.setattr(hstu.logger, "warning", warn)
    weight = torch.arange(6.0).reshape(3, 2)
    loaded = model.load_weights(
        iter([("", weight), ("extra", weight), ("fc.weight", weight), ("mask", torch.ones(2))])
    )
    assert loaded == {"fc.weight", "mask"}
    assert torch.equal(model.fc.weight, weight) and model.mask.tolist() == [1, 1]
    assert warn.call_count == 1 and "extra" in warn.call_args.args
    assert model.load_weights([]) == set()


@pytest.mark.l1
def test_dummy_weights(hstu, monkeypatch):
    model = _model(hstu)
    model.config.use_random_model = True
    init = Mock()
    monkeypatch.setattr(hstu, "initialize_single_dummy_weight", init)
    assert model.load_weights([("unexpected", torch.ones(1))]) is None
    assert [call.kwargs["name"] for call in init.call_args_list] == ["fc.weight"]


def _model_with_projections(hstu, monkeypatch, tp):
    class Row(nn.Linear):
        input_size = 12

    class Merged(nn.Linear):
        output_sizes = [4] * 4

    model = _model(hstu)
    model.proj = Row(Row.input_size // tp, 2, bias=False)
    model.uvqk = Merged(2, sum(Merged.output_sizes) // tp)
    monkeypatch.setattr(hstu, "RowParallelLinear", Row)
    monkeypatch.setattr(hstu, "MergedColumnParallelLinear", Merged)
    monkeypatch.setattr(hstu, "get_tensor_model_parallel_world_size", lambda: tp)
    return model


@pytest.mark.l1
@pytest.mark.parametrize("tp", [1, 2, 4])
def test_projection_layouts(hstu, monkeypatch, tp):
    model = _model_with_projections(hstu, monkeypatch, tp)
    data = {
        "uvqk.weight": torch.arange(32.0).view(16, 2),
        "uvqk.bias": torch.arange(16.0),
        "proj.weight": torch.arange(24.0).view(2, 12),
    }
    params = dict(model.named_parameters())
    for name in data:
        params[name].weight_loader = Mock()
    assert model.load_weights(data.items()) == set(data)
    for name in ("uvqk.weight", "uvqk.bias"):
        calls = params[name].weight_loader.call_args_list
        assert len(calls) == 4
        for idx, call in enumerate(calls):
            param, shard, shard_id = call.args
            assert param is params[name] and shard_id == idx and shard.is_contiguous()
            assert torch.equal(shard, data[name][idx * 4 : (idx + 1) * 4])
    if tp == 1:
        assert torch.equal(model.proj.weight, data["proj.weight"])
        model.proj.weight.weight_loader.assert_not_called()
    else:
        expected = data["proj.weight"].view(2, 3, tp, -1).transpose(1, 2).reshape(2, 12)
        model.proj.weight.weight_loader.assert_called_once()
        assert torch.equal(model.proj.weight.weight_loader.call_args.args[1], expected)


@pytest.mark.l1
@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize(
    "param_name, shape",
    [
        pytest.param("weight", (15, 2), id="weight-too-few-rows"),
        pytest.param("weight", (17, 2), id="weight-too-many-rows"),
        pytest.param("weight", (16, 3), id="weight-wrong-columns"),
        pytest.param("bias", (15,), id="bias-too-few-rows"),
        pytest.param("bias", (17,), id="bias-too-many-rows"),
    ],
)
def test_load_weights_rejects_invalid_uvqk_shape(hstu, monkeypatch, tp, param_name, shape):
    model = _model_with_projections(hstu, monkeypatch, tp)
    param = getattr(model.uvqk, param_name)
    param.weight_loader = Mock()
    expected_shape = (sum(model.uvqk.output_sizes), *param.shape[1:])
    name = f"uvqk.{param_name}"
    with pytest.raises(ValueError) as exc_info:
        model.load_weights([(name, torch.zeros(shape))])
    assert f"{name} expected shape {expected_shape}" in str(exc_info.value)
    param.weight_loader.assert_not_called()


@pytest.mark.l1
@pytest.mark.parametrize("rows, cols", [(2, 13), (2, 18), (3, 12)])
def test_load_weights_rejects_invalid_projection_shape(hstu, monkeypatch, rows, cols):
    model = _model_with_projections(hstu, monkeypatch, tp=2)
    model.proj.weight.weight_loader = Mock()
    with pytest.raises(ValueError, match=r"proj\.weight expected shape \(2, 12\)"):
        model.load_weights([("proj.weight", torch.zeros(rows, cols))])
    model.proj.weight.weight_loader.assert_not_called()


@pytest.mark.l1
@pytest.mark.parametrize("width", range(13, 18))
def test_repack_stu_output_weight_rejects_non_divisible_width(hstu, width):
    with pytest.raises(ValueError, match="input width divisible"):
        hstu._repack_stu_output_weight(torch.zeros(2, width), tp_size=2)


@pytest.mark.l1
def test_legacy_checkpoint_prefix_is_renamed(hstu, monkeypatch):
    model = _model(hstu)
    model._feature_encoder = nn.Module()
    model._feature_encoder._input_preprocessor = nn.Module()
    model._feature_encoder._input_preprocessor.foo = nn.Parameter(torch.zeros(2))
    monkeypatch.setattr(hstu, "get_tensor_model_parallel_world_size", lambda: 1)
    value = torch.tensor([1.0, 2.0])
    loaded = model.load_weights([("model._input_preprocessor.foo", value)])
    assert torch.equal(model._feature_encoder._input_preprocessor.foo, value)
    assert loaded == {
        "model._input_preprocessor.foo",
        "_feature_encoder._input_preprocessor.foo",
    }


@pytest.mark.l1
def test_prepare_inputs(hstu):
    model = _model(hstu)
    config = model.config
    emb = hstu.HSTUEmbedding(config)
    ids = torch.tensor([1, 11, 2, 13, 7, 8, 3, 10, 4])
    positions = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2])
    features = hstu.preprocess_ranking_batch(
        ids,
        positions,
        [0, 6, 9],
        [2, 1],
        (2, 3),
        config=config,
        context_timestamps=torch.zeros(config.contextual_seq_len, dtype=torch.long),
        device=ids.device,
    )
    assert features.lengths.tolist() == [4, 2]
    assert features.model_lengths.tolist() == [5, 3]
    assert features.target_counts.tolist() == [2, 1]
    assert features.candidate_ids.tolist() == [7, 8, 4]
    assert features.actions.tolist() == [[1, 3, 0, 0], [0, 0, 0, 0]]
    assert features.timestamps.tolist() == [[0, 0, 2, 2, 2], [0, 0, 0, 0, 0]]
    assert features.user_ids.tolist() == [2, 3]
    assert features.has_user_ids is True
    assert features.token_index.tolist() == list(range(8))
    assert features.candidate_index.tolist() == [3, 4, 7]
    items = torch.tensor([[1, 2, 7, 8], [3, 4, 0, 0]])
    assert torch.equal(features.item_ids, items)
    assert torch.equal(features.category_ids, items % 3)
    assert emb.embed_candidates(features.candidate_ids).shape == (3, 4)
    with pytest.raises(ValueError, match="pairs"):
        hstu.preprocess_ranking_batch(
            ids,
            torch.arange(9),
            [0, 5],
            [2],
            (9,),
            config=config,
            context_timestamps=torch.zeros(config.contextual_seq_len, dtype=torch.long),
            device=ids.device,
        )


@pytest.mark.l1
def test_prepare_inputs_short_first(hstu):
    config = _model(hstu).config
    ids = torch.tensor([3, 10, 4, 1, 11, 2, 13, 7, 8])
    positions = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4, 5])
    features = hstu.preprocess_ranking_batch(
        ids,
        positions,
        [0, 3, 9],
        [1, 2],
        (2, 3),
        config=config,
        context_timestamps=torch.zeros(config.contextual_seq_len, dtype=torch.long),
        device=ids.device,
    )
    assert features.model_lengths.tolist() == [3, 5]
    assert features.token_index.tolist() == [0, 1, 2, 5, 6, 7, 8, 9]
    assert features.candidate_index.tolist() == [2, 6, 7]
    assert features.candidate_ids.tolist() == [4, 7, 8]


@pytest.mark.l1
def test_run_ranking_scatters_candidates_to_raw_tails(hstu, monkeypatch):
    model = _model(hstu)
    model._context_timestamps = torch.zeros(1, dtype=torch.long)
    features = NS(candidate_ids=torch.tensor([1, 2, 3]))
    model._embedding_collection = Mock()
    model._embedding_collection.embed_candidates.return_value = torch.zeros(3, 4)
    model._feature_encoder = Mock(return_value=(torch.zeros(3, 2), torch.zeros(3)))
    model.model = Mock(return_value=torch.zeros(3, 2))
    model._ranking_head = Mock(return_value=torch.zeros(3, 2))
    model._dense_module = Mock(return_value=torch.tensor([[0.25], [0.5], [0.75]]))
    preprocess = Mock(return_value=features)
    monkeypatch.setattr(hstu, "preprocess_ranking_batch", preprocess)
    monkeypatch.setattr(hstu, "get_forward_context", lambda: NS(attn_metadata=object()))
    build = Mock(return_value=object())
    attach = Mock()
    monkeypatch.setattr(hstu, "build_hstu_attention_metadata", build)
    monkeypatch.setattr(hstu, "attach_hstu_attention_metadata", attach)
    qsl = [0, 6, 9]
    candidate_num = [2, 1]
    user_ids = (9, 12)
    ids = torch.zeros(9, dtype=torch.long)
    positions = torch.arange(9)
    result = model._run_ranking(ids, positions, qsl, candidate_num, user_ids)
    assert result.flatten().tolist() == [0, 0, 0, 0, 0.25, 0.5, 0, 0, 0.75]
    assert model.compute_logits(result) is result
    preprocess.assert_called_once_with(
        ids,
        positions,
        qsl,
        candidate_num,
        user_ids,
        config=model.config,
        context_timestamps=model._context_timestamps,
        device=ids.device,
    )
    assert build.call_args.args[0] == [4, 2]
    assert build.call_args.args[1] == candidate_num
    assert build.call_args.kwargs == {"context_len": 1, "device": ids.device}
    assert attach.call_count == 1
