# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Configuration classes for the dense HSTU model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, cast

from transformers.configuration_utils import PretrainedConfig

__all__ = ["HSTUConfig", "HSTUEmbeddingConfig", "RankingConfig"]


@dataclass(frozen=True)
class HSTUEmbeddingConfig:
    table_name: str = ""
    vocab_size: int = 0
    dim: int = 0

    def __post_init__(self) -> None:
        if not self.table_name:
            raise ValueError("HSTU embedding table_name must be non-empty")
        if type(self.vocab_size) is not int or self.vocab_size <= 0:
            raise ValueError(
                f"HSTU embedding table {self.table_name!r} requires a positive vocab_size"
            )
        if type(self.dim) is not int or self.dim <= 0:
            raise ValueError(f"HSTU embedding table {self.table_name!r} requires a positive dim")


@dataclass
class RankingConfig:
    user_embedding_min_length: int = 20
    embedding_configs: list[dict[str, Any] | HSTUEmbeddingConfig] | None = field(
        default_factory=lambda: cast(
            list[dict[str, Any] | HSTUEmbeddingConfig],
            [
                HSTUEmbeddingConfig(table_name="item", vocab_size=4096, dim=512),
                HSTUEmbeddingConfig(table_name="user", vocab_size=1024, dim=512),
                HSTUEmbeddingConfig(table_name="category", vocab_size=128, dim=512),
            ],
        )
    )

    def __post_init__(self) -> None:
        if type(self.user_embedding_min_length) is not int or self.user_embedding_min_length < 0:
            raise ValueError("user_embedding_min_length must be a non-negative integer")
        embedding_configs = [
            config if isinstance(config, HSTUEmbeddingConfig) else HSTUEmbeddingConfig(**config)
            for config in self.embedding_configs or ()
        ]
        self.embedding_configs = cast(
            list[dict[str, Any] | HSTUEmbeddingConfig],
            embedding_configs,
        )
        table_names = [config.table_name for config in embedding_configs]
        if len(table_names) != len(set(table_names)):
            raise ValueError("HSTU embedding table names must be unique")


class HSTUConfig(PretrainedConfig):
    """HSTU model geometry and canonical per-table embedding declarations."""

    model_type = "hstu"

    def __init__(
        self,
        hidden_size: int = 4096,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 16,
        head_dim: int = 256,
        num_position_buckets: int = 8192,
        num_time_buckets: int = 2048,
        contextual_seq_len: int = 1,
        preprocessor_hidden_dim: int = 256,
        action_embedding_dim: int = 8,
        action_weights: list[int] | None = None,
        input_item_vocab_size: int | None = None,
        layernorm_epsilon: float = 1e-7,
        task_config: dict[str, Any] | RankingConfig | None = None,
        use_random_model: bool = False,
        **kwargs: Any,
    ) -> None:
        if type(contextual_seq_len) is not int or contextual_seq_len != 1:
            raise ValueError(
                "HSTU contextual_seq_len must be 1 until the preprocessor supports "
                "multiple context tokens"
            )
        max_seq_len = kwargs.pop("max_seq_len", None)
        if max_seq_len is not None and "max_position_embeddings" not in kwargs:
            kwargs["max_position_embeddings"] = max_seq_len
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.num_position_buckets = num_position_buckets
        self.num_time_buckets = num_time_buckets
        self.contextual_seq_len = contextual_seq_len
        self.preprocessor_hidden_dim = preprocessor_hidden_dim
        self.action_embedding_dim = action_embedding_dim
        self.action_weights = action_weights or [1, 2, 4, 8, 16]
        self.layernorm_epsilon = layernorm_epsilon
        self.task_config = (
            task_config
            if isinstance(task_config, RankingConfig)
            else RankingConfig(**(task_config or {}))
        )
        for table_name in ("item", "user", "category"):
            self.embedding_config(table_name)
        item_vocab_size = self.embedding_config("item").vocab_size
        self.input_item_vocab_size = (
            item_vocab_size if input_item_vocab_size is None else input_item_vocab_size
        )
        if type(self.input_item_vocab_size) is not int or self.input_item_vocab_size <= 0:
            raise ValueError("input_item_vocab_size must be a positive integer")
        self.use_random_model = use_random_model
        super().__init__(**kwargs)

    def embedding_config(self, table_name: str) -> HSTUEmbeddingConfig:
        """Return the configured lookup table for ``table_name``."""
        embedding_configs = self.task_config.embedding_configs
        if embedding_configs is None:
            raise ValueError("HSTU embedding configurations were not initialized")
        for config in cast(list[HSTUEmbeddingConfig], embedding_configs):
            if config.table_name == table_name:
                return config
        raise ValueError(f"Missing HSTU embedding configuration for {table_name!r}")

    def to_dict(self) -> dict[str, Any]:
        config_dict = super().to_dict()
        config_dict["task_config"] = asdict(self.task_config)
        return config_dict
