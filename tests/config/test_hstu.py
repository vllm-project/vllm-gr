# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# mypy: disable-error-code="attr-defined,no-untyped-def,no-any-return,misc,arg-type,var-annotated,union-attr,return-value,func-returns-value,no-untyped-call,operator,index,valid-type,no-redef,has-type,type-arg"
"""HSTU config parsing and registry classification without device imports."""

from types import SimpleNamespace

import pytest

from vllm_gr.models.config.hstu import HSTUConfig, HSTUEmbeddingConfig, RankingConfig
from vllm_gr.models.registry import (
    MODEL_REGISTRY,
    model_registration,
    ranking_gr_model,
    ranking_model_registration,
    ranking_model_requested_from_config,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_config_round_trip() -> None:
    cfg = HSTUConfig(max_seq_len=120, input_item_vocab_size=100)
    assert cfg.max_position_embeddings == 120
    assert cfg.action_weights == [1, 2, 4, 8, 16]
    data = cfg.to_dict()
    assert data["model_type"] == "hstu"
    tables = data["task_config"]["embedding_configs"]
    assert [(t["table_name"], t["vocab_size"], t["dim"]) for t in tables] == [
        ("item", 4096, 512),
        ("user", 1024, 512),
        ("category", 128, 512),
    ]
    restored = HSTUConfig.from_dict(data)
    assert restored.task_config == cfg.task_config
    assert restored.input_item_vocab_size == 100
    assert HSTUConfig(max_seq_len=1, max_position_embeddings=32).max_position_embeddings == 32
    assert HSTUConfig().input_item_vocab_size == 4096


@pytest.mark.parametrize("bad", [True, 0, -2, "2", 1.5])
def test_embedding_dimensions_are_positive_integers(bad) -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        HSTUEmbeddingConfig("item", bad, 16)
    with pytest.raises(ValueError, match="dim"):
        HSTUEmbeddingConfig("user", 16, bad)
    with pytest.raises(ValueError, match="input_item_vocab_size"):
        HSTUConfig(input_item_vocab_size=bad)


def test_required_embedding_tables() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        HSTUEmbeddingConfig("", 1, 2)
    item = HSTUEmbeddingConfig("item", 1, 2)
    with pytest.raises(ValueError, match="unique"):
        RankingConfig(embedding_configs=[item, item])
    for missing in ("item", "user", "category"):
        tables = [
            table for table in RankingConfig().embedding_configs if table.table_name != missing
        ]
        with pytest.raises(ValueError, match=missing):
            HSTUConfig(task_config=RankingConfig(embedding_configs=tables))


@pytest.mark.parametrize("bad", [True, -1, "20", 1.5])
def test_user_embedding_threshold_is_non_negative_integer(bad) -> None:
    with pytest.raises(ValueError, match="user_embedding_min_length"):
        RankingConfig(user_embedding_min_length=bad)


@pytest.mark.parametrize("bad", [0, 2, True, "1", 1.0])
def test_contextual_seq_len_must_be_one(bad) -> None:
    with pytest.raises(ValueError, match="contextual_seq_len"):
        HSTUConfig(contextual_seq_len=bad)


def test_embedding_mixed_declarations() -> None:
    """Dicts and dataclasses mix, an extra table survives, order is kept."""
    brand = HSTUEmbeddingConfig(table_name="brand", vocab_size=9, dim=2)
    cfg = HSTUConfig(
        task_config={
            "embedding_configs": [
                {"table_name": "user", "vocab_size": 4, "dim": 2},
                brand,
                {"table_name": "item", "vocab_size": 10, "dim": 2},
                {"table_name": "category", "vocab_size": 3, "dim": 2},
            ]
        }
    )
    assert [t.table_name for t in cfg.task_config.embedding_configs] == [
        "user",
        "brand",
        "item",
        "category",
    ]
    assert cfg.embedding_config("brand") == brand
    assert cfg.embedding_config("item").vocab_size == 10
    assert cfg.input_item_vocab_size == 10

    data = cfg.to_dict()
    assert data["task_config"]["embedding_configs"][1] == {
        "table_name": "brand",
        "vocab_size": 9,
        "dim": 2,
    }
    restored = HSTUConfig.from_dict(data)
    assert [t.table_name for t in restored.task_config.embedding_configs] == [
        "user",
        "brand",
        "item",
        "category",
    ]
    assert restored.embedding_config("brand") == brand

    with pytest.raises(ValueError, match="'device'"):
        cfg.embedding_config("device")
    # An extra table does not relax the duplicate-name rule.
    with pytest.raises(ValueError, match="unique"):
        HSTUConfig(
            task_config={
                "embedding_configs": [
                    {"table_name": "item", "vocab_size": 1, "dim": 2},
                    {"table_name": "user", "vocab_size": 1, "dim": 2},
                    {"table_name": "category", "vocab_size": 1, "dim": 2},
                    brand,
                    brand,
                ]
            }
        )


def test_registry_scope() -> None:
    hf_config = HSTUConfig(architectures=["HSTUForCausalLM"])
    cfg = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config))
    entry = model_registration(cfg)
    assert entry is MODEL_REGISTRY["hstu"]
    assert entry.config_cls is HSTUConfig
    assert ranking_model_registration(cfg) is entry
    assert ranking_gr_model(cfg)
    assert entry.architectures == {"HSTUForCausalLM": "vllm_gr.models.model.hstu:HSTUForCausalLM"}
    assert set(entry.attention_backends) == {"cuda"}
    assert entry.attention_backends["cuda"].endswith(".CudaHSTUAttentionBackend")

    direct_architecture = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="HSTUForCausalLM",
            hf_config=HSTUConfig(),
        )
    )
    assert ranking_model_registration(direct_architecture) is entry

    other_architecture = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=HSTUConfig(architectures=["OtherForCausalLM"]),
        )
    )
    assert model_registration(other_architecture) is entry
    assert ranking_model_registration(other_architecture) is None
    assert not ranking_gr_model(other_architecture)

    other_model = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="other"))
    )
    assert model_registration(other_model) is None
    assert ranking_model_registration(other_model) is None
    assert ranking_model_registration(None) is None


def test_raw_ranking_config_classification() -> None:
    assert ranking_model_requested_from_config({"architectures": ["HSTUForCausalLM"]})
    assert ranking_model_requested_from_config(
        {"architectures": ["HSTUForCausalLM", "OtherForCausalLM"]}
    )
    assert not ranking_model_requested_from_config({"architectures": ["OtherForCausalLM"]})
    assert not ranking_model_requested_from_config({"architectures": []})
    assert not ranking_model_requested_from_config({"architectures": "HSTUForCausalLM"})
    assert not ranking_model_requested_from_config({})
