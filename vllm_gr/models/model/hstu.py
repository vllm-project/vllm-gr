# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Inference-only dense HSTU model."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import accumulate, chain, islice
from typing import Any, Optional

import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.distributed import (
    divide,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import LayerNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    initialize_single_dummy_weight,
)
from vllm.model_executor.models.utils import make_layers, maybe_prefix
from vllm.platforms import current_platform

from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.models.registry import get_model_attention_backend
from vllm_gr.v1.attention.backends.hstu_attn import (
    attach_hstu_attention_metadata,
    build_hstu_attention_metadata,
    get_query_start_loc,
)

logger = init_logger(__name__)


class _SwishLayerNormMLP(torch.nn.Sequential):
    """DLRMv3 MLP with x * sigmoid(LayerNorm(x)) between projections."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        output_norm: bool = True,
    ) -> None:
        super().__init__(
            torch.nn.Linear(input_dim, hidden_dim),
            LayerNorm(hidden_dim),
            torch.nn.Linear(hidden_dim, output_dim),
        )
        if output_norm:
            self.append(LayerNorm(output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self[0](x)
        x = x * torch.sigmoid(self[1](x))
        x = self[2](x)
        return self[3](x) if len(self) > 3 else x


@dataclass(frozen=True)
class _HSTUBatch:
    item_embeddings: torch.Tensor
    category_embeddings: torch.Tensor
    actions: torch.Tensor
    user_embeddings: torch.Tensor
    timestamps: torch.Tensor
    candidate_ids: torch.Tensor
    sequence_lengths: list[int]
    target_counts: list[int]


class HSTUEmbedding(torch.nn.Module):
    def __init__(self, hstu_config: HSTUConfig):
        super().__init__()
        self.config = hstu_config
        item_config = hstu_config.embedding_config("item")
        user_config = hstu_config.embedding_config("user")
        category_config = hstu_config.embedding_config("category")
        self._item_embedding = torch.nn.Embedding(item_config.vocab_size, item_config.dim)
        self._user_embedding = torch.nn.Embedding(user_config.vocab_size, user_config.dim)
        self._category_embedding = torch.nn.Embedding(
            category_config.vocab_size, category_config.dim
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._item_embedding(input_ids)

    def embed_items(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self._item_embedding(item_ids)

    def embed_categories(self, category_ids: torch.Tensor) -> torch.Tensor:
        return self._category_embedding(category_ids)

    def embed_users(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self._user_embedding(user_ids)

    def embed_candidates(self, candidate_ids: torch.Tensor) -> torch.Tensor:
        item_embeddings = self.embed_items(candidate_ids)
        category_config = self.config.embedding_config("category")
        category_embeddings = self.embed_categories(candidate_ids % category_config.vocab_size)
        return torch.cat((item_embeddings, category_embeddings), dim=-1)


class HSTUPredictionHead(torch.nn.Module):
    def __init__(self, hstu_config: HSTUConfig) -> None:
        super().__init__()
        candidate_embedding_dim = (
            hstu_config.embedding_config("item").dim + hstu_config.embedding_config("category").dim
        )
        self._item_embedding_mlp = _SwishLayerNormMLP(
            candidate_embedding_dim, 512, hstu_config.hidden_size
        )
        self._multitask_module = torch.nn.Module()
        self._multitask_module._prediction_module = _SwishLayerNormMLP(
            hstu_config.hidden_size, 512, 1, False
        )

    def forward(
        self,
        user_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        item_embeddings = self._item_embedding_mlp(item_embeddings)
        prediction_output = self._multitask_module._prediction_module(
            user_embeddings * item_embeddings
        )
        return torch.sigmoid(prediction_output)


class HSTUInferLayer(torch.nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: HSTUConfig = vllm_config.model_config.hf_config
        self._hidden_dim = config.head_dim
        self._num_heads = config.num_attention_heads
        self._embedding_dim = config.hidden_size
        self._eps = config.layernorm_epsilon
        self._tp_size = get_tensor_model_parallel_world_size()
        self._tp_rank = get_tensor_model_parallel_rank()
        self._linear_dim = self._hidden_dim * self._num_heads
        self._local_heads = divide(self._num_heads, self._tp_size)
        self._local_linear_dim = divide(self._linear_dim, self._tp_size)
        dtype = vllm_config.model_config.dtype
        self._linear_uvqk = MergedColumnParallelLinear(
            input_size=self._embedding_dim,
            output_sizes=[self._linear_dim] * 4,
            bias=True,
            params_dtype=dtype,
            quant_config=None,
            prefix=f"{prefix}.linear_uvqk",
            return_bias=False,
        )
        self._input_layernorm = LayerNorm(self._embedding_dim, self._eps)
        self.self_attn = Attention(
            num_heads=self._local_heads,
            head_size=self._hidden_dim,
            scale=1.0 / math.sqrt(self._hidden_dim),
            num_kv_heads=self._local_heads,
            prefix=f"{prefix}.self_attn",
            attn_backend=get_model_attention_backend(vllm_config),
        )
        self._output_layernorm = LayerNorm(self._linear_dim, self._eps)
        self._linear_proj = RowParallelLinear(
            input_size=3 * self._linear_dim,
            output_size=self._embedding_dim,
            bias=False,
            input_is_parallel=True,
            reduce_results=True,
            params_dtype=dtype,
            quant_config=None,
            prefix=f"{prefix}.linear_proj",
            return_bias=False,
        )

    def forward(self, layer_input: torch.Tensor) -> torch.Tensor:
        normed_input = self._input_layernorm(layer_input)
        uvqk = self._linear_uvqk(normed_input)
        user, value, query, key = torch.split(uvqk, [self._local_linear_dim] * 4, dim=-1)
        user = F.silu(user)
        # split leaves the head axis striding over the full uvqk row, so
        # the fused kernel would read past the packed query block.
        # Pack each projection before handing it to attention.
        query = query.view(-1, self._local_heads, self._hidden_dim).contiguous()
        key = key.view(-1, self._local_heads, self._hidden_dim).contiguous()
        value = value.view(-1, self._local_heads, self._hidden_dim).contiguous()
        attn_output = self.self_attn(query, key, value).flatten(1)
        full_attn_output = (
            tensor_model_parallel_all_gather(attn_output) if self._tp_size > 1 else attn_output
        )
        normed_output = self._output_layernorm(full_attn_output)
        rank_start = self._tp_rank * self._local_linear_dim
        rank_end = rank_start + self._local_linear_dim
        output = torch.cat(
            (user, attn_output, user * normed_output[:, rank_start:rank_end]), dim=-1
        )
        _r = layer_input + self._linear_proj(output)
        return _r


class HSTUModel(torch.nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: HSTUConfig = vllm_config.model_config.hf_config
        self.vllm_config = vllm_config
        self.config = config
        self.register_buffer(
            "_context_timestamps",
            torch.zeros(config.contextual_seq_len, dtype=torch.long),
            persistent=False,
        )
        self._input_preprocessor = _InputPreprocessor(config)
        self._positional_encoder = _PositionalEncoder(config)
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda *, prefix: HSTUInferLayer(
                vllm_config=vllm_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        self._output_postprocessor = _OutputPostprocessor(config)

    def forward(self, batch: _HSTUBatch) -> torch.Tensor:
        model_lengths = [
            length + self.config.contextual_seq_len for length in batch.sequence_lengths
        ]
        lengths = torch.tensor(
            batch.sequence_lengths,
            dtype=torch.int32,
            device=batch.timestamps.device,
        )
        model_lengths_tensor = lengths + self.config.contextual_seq_len
        num_targets = torch.tensor(
            batch.target_counts,
            dtype=torch.int32,
            device=batch.timestamps.device,
        )
        timestamps = torch.cat(
            (
                self._context_timestamps.expand(len(model_lengths), -1),
                batch.timestamps,
            ),
            dim=1,
        )
        hidden_states = self._input_preprocessor(
            batch.item_embeddings,
            batch.category_embeddings,
            batch.actions,
            batch.user_embeddings,
            lengths,
            num_targets,
        )
        hidden_states = self._positional_encoder(
            hidden_states,
            model_lengths_tensor,
            timestamps,
            num_targets,
        )

        total_tokens = sum(model_lengths)
        hidden_states = torch.cat(
            [hidden_states[index, :length] for index, length in enumerate(model_lengths)]
        )
        if hidden_states.shape[0] != total_tokens:
            raise RuntimeError("HSTU token count mismatch")

        model_qsl = [0, *accumulate(model_lengths)]

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states = layer(hidden_states)

        candidate_user_embeddings = torch.cat(
            [
                hidden_states[end - count : end]
                for end, count in zip(model_qsl[1:], batch.target_counts, strict=True)
            ]
        )
        candidate_timestamps = torch.cat(
            [
                timestamps[index, length - count : length]
                for index, (length, count) in enumerate(
                    zip(model_lengths, batch.target_counts, strict=True)
                )
            ]
        )
        return self._output_postprocessor(
            candidate_user_embeddings,
            candidate_timestamps,
        )


class HSTUForCausalLM(torch.nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if current_platform.device_type not in ("cuda", "npu"):
            raise RuntimeError("dense HSTU ranking mode requires CUDA or Ascend NPU")
        if vllm_config.model_config.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("dense HSTU ranking mode requires float16 or bfloat16")
        self.config: HSTUConfig = vllm_config.model_config.hf_config
        self.model_config = vllm_config.model_config
        self._embedding_collection = HSTUEmbedding(self.config)
        self.model = HSTUModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self._dense_module = HSTUPredictionHead(self.config)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._embedding_collection.embed_input_ids(input_ids)

    def _prepare_batch_inputs(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        qsl: list[int],
        num_targets: list[int],
        user_ids: tuple[int, ...] | None,
    ) -> _HSTUBatch:
        """Build the embedding inputs for one ranking batch.

        Callers must keep item ids inside the item table and user ids inside
        the user table; out-of-range ids are not wrapped here.
        """

        batch_size = len(num_targets)
        sequence_lengths = []
        for index, count in enumerate(num_targets):
            history_tokens = qsl[index + 1] - qsl[index] - count
            if history_tokens % 2:
                raise ValueError("HSTU history must be [item, action] pairs")
            sequence_lengths.append(history_tokens // 2 + count)
        max_seq_len = max(sequence_lengths)
        item_ids, category_ids, actions, timestamps = input_ids.new_zeros(
            (4, batch_size, max_seq_len), dtype=torch.long
        ).unbind(0)
        category_config = self.config.embedding_config("category")
        batch_user_ids = []

        for index, count in enumerate(num_targets):
            start, end = qsl[index], qsl[index + 1]
            history = input_ids[start : end - count]
            history_items = history[0::2]
            history_actions = history[1::2]
            candidates = input_ids[end - count : end]
            sequence_items = torch.cat((history_items, candidates))
            if user_ids is None:
                user_id = int(history_items[0]) if history_items.numel() else 0
            else:
                user_id = int(user_ids[index])
            batch_user_ids.append(user_id)

            length = sequence_lengths[index]
            item_ids[index, :length] = sequence_items
            category_ids[index, :length] = sequence_items % category_config.vocab_size
            actions[index, : history_items.numel()] = (
                history_actions - self.config.input_item_vocab_size
            ).clamp_min(0)
            timestamps[index, : history_items.numel()] = positions[
                start : start + 2 * history_items.numel() : 2
            ]
            query_position = (
                timestamps[index, history_items.numel() - 1]
                if history_items.numel()
                else positions.new_zeros(())
            )
            timestamps[index, history_items.numel() : length] = query_position

        return _HSTUBatch(
            item_embeddings=self._embedding_collection.embed_items(item_ids),
            category_embeddings=self._embedding_collection.embed_categories(category_ids),
            actions=actions,
            user_embeddings=self._embedding_collection.embed_users(
                torch.tensor(batch_user_ids, device=input_ids.device)
            ),
            timestamps=timestamps,
            candidate_ids=torch.cat(
                [
                    input_ids[end - count : end]
                    for end, count in zip(qsl[1:], num_targets, strict=True)
                ]
            ),
            sequence_lengths=sequence_lengths,
            target_counts=num_targets,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        if "ranking_batch" not in kwargs:
            raise RuntimeError("HSTU ranking forward requires ranking_batch in model inputs")
        ranking_batch: Any = kwargs["ranking_batch"]
        if ranking_batch is None:
            return input_ids.new_zeros((input_ids.shape[0], 1), dtype=self.model_config.dtype)

        num_targets = list(ranking_batch.candidate_num)
        forward_context = get_forward_context()
        query_start_loc = get_query_start_loc(
            forward_context.attn_metadata,
            len(num_targets),
        )
        qsl = query_start_loc.tolist()
        batch = self._prepare_batch_inputs(
            input_ids,
            positions,
            qsl,
            num_targets,
            ranking_batch.uids,
        )
        attention_metadata = build_hstu_attention_metadata(
            query_start_loc,
            batch.target_counts,
            context_len=self.config.contextual_seq_len,
            device=input_ids.device,
        )
        attach_hstu_attention_metadata(
            forward_context.attn_metadata,
            attention_metadata,
        )
        candidate_user_embeddings = self.model(batch)
        scores = self._dense_module(
            candidate_user_embeddings,
            self._embedding_collection.embed_candidates(batch.candidate_ids),
        )
        result = scores.new_zeros((input_ids.shape[0], 1))
        offset = 0
        for index, count in enumerate(num_targets):
            end = qsl[index + 1]
            result[end - count : end] = scores[offset : offset + count]
            offset += count
        return result

    def compute_logits(self, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
        return hidden_states

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str] | None:
        """Load a converted checkpoint.

        The MLCommons checkpoint is rewritten by
        ``tools/model_converters/convert_hstu.py`` so that every tensor is
        already keyed by the name this module exposes; only the tensor-parallel
        and merged-projection layouts remain to be handled here.
        """
        if self.config.use_random_model:
            for name, tensor in chain(self.named_parameters(), self.named_buffers()):
                initialize_single_dummy_weight(tensor, name=name)
            return None

        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        modules = dict(self.named_modules())
        tp_size = get_tensor_model_parallel_world_size()
        loaded: set[str] = set()

        for name, weight in weights:
            if not name:
                continue
            if name in buffers:
                buffers[name].copy_(weight)
                loaded.add(name)
                continue
            param = params.get(name)
            if param is None:
                logger.warning("HSTU checkpoint weight %s has no parameter", name)
                continue
            module = modules.get(name.rpartition(".")[0])
            if isinstance(module, MergedColumnParallelLinear):
                shards = weight.chunk(len(module.output_sizes), dim=0)
                for shard_id, shard in enumerate(shards):
                    param.weight_loader(param, shard.contiguous(), shard_id)
            elif isinstance(module, RowParallelLinear) and tp_size > 1:
                param.weight_loader(param, _repack_stu_output_weight(weight, tp_size))
            else:
                default_weight_loader(param, weight)
            loaded.add(name)

        return loaded


def _repack_stu_output_weight(
    weight: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    """Reorder the ``[user | attention | product]`` columns into per-rank blocks.

    ``HSTUInferLayer`` concatenates ``(user, attention, user * normalised)`` and
    only keeps its own tensor-parallel slice of the normalised term, so each
    rank must see its three group slices contiguously.
    """

    groups = 3
    per_group = weight.shape[1] // groups
    per_rank = per_group // tp_size
    blocks = []
    for rank in range(tp_size):
        for group in range(groups):
            start = group * per_group + rank * per_rank
            blocks.append(weight[:, start : start + per_rank])
    return torch.cat(blocks, dim=1)


class _ActionEncoder(torch.nn.Module):
    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        action_weights = list(config.action_weights)
        self.register_buffer("_combined_action_weights", torch.tensor(action_weights))
        self._action_embedding_table = torch.nn.Parameter(
            torch.empty(len(action_weights), config.action_embedding_dim)
        )
        self._target_action_embedding_table = torch.nn.Parameter(
            torch.empty(1, len(action_weights) * config.action_embedding_dim)
        )

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        exploded = (actions.unsqueeze(-1) & self._combined_action_weights) > 0
        return (exploded.unsqueeze(-1) * self._action_embedding_table).flatten(-2, -1)


class _InputPreprocessor(torch.nn.Module):
    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        hidden_dim = config.preprocessor_hidden_dim
        embedding_dim = config.hidden_size
        item_dim = config.embedding_config("item").dim
        category_dim = config.embedding_config("category").dim
        user_dim = config.embedding_config("user").dim
        max_seq_len = getattr(config, "max_position_embeddings", config.num_position_buckets)
        self.register_buffer("_token_positions", torch.arange(max_seq_len), persistent=False)
        self.register_buffer(
            "_context_positions", torch.arange(config.contextual_seq_len), persistent=False
        )
        self._content_embedding_mlp = _SwishLayerNormMLP(item_dim, hidden_dim, embedding_dim)
        self._additional_embedding_mlp = _SwishLayerNormMLP(category_dim, hidden_dim, embedding_dim)
        self._action_encoder = _ActionEncoder(config)
        self._action_embedding_mlp = _SwishLayerNormMLP(
            len(config.action_weights) * config.action_embedding_dim,
            hidden_dim,
            embedding_dim,
        )
        self._batched_contextual_linear = ReplicatedLinear(
            user_dim, embedding_dim, return_bias=False
        )

    def forward(
        self,
        item_embeddings: torch.Tensor,
        category_embeddings: torch.Tensor,
        actions: torch.Tensor,
        user_embeddings: torch.Tensor,
        lengths: torch.Tensor,
        num_targets: torch.Tensor,
    ) -> torch.Tensor:
        output = self._content_embedding_mlp(item_embeddings)
        output = output + self._additional_embedding_mlp(category_embeddings)

        action_embeddings = self._action_encoder(actions)
        positions = self._token_positions[: actions.shape[1]]
        is_target = (positions >= lengths[:, None] - num_targets[:, None]) & (
            positions < lengths[:, None]
        )
        target_action = self._action_encoder._target_action_embedding_table.view(1, 1, -1)
        action_embeddings = torch.where(is_target[..., None], target_action, action_embeddings)
        output = output + self._action_embedding_mlp(action_embeddings)

        contextual = self._batched_contextual_linear(user_embeddings)
        return torch.cat((contextual.unsqueeze(1), output), dim=1)


class _PositionalEncoder(torch.nn.Module):
    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        embedding_dim = config.hidden_size
        self.num_position_buckets = config.num_position_buckets
        self.num_time_buckets = config.num_time_buckets
        self.contextual_seq_len = config.contextual_seq_len
        max_seq_len = getattr(config, "max_position_embeddings", config.num_position_buckets)
        self.register_buffer(
            "_token_positions",
            torch.arange(max_seq_len + self.contextual_seq_len),
            persistent=False,
        )
        self.register_buffer(
            "_context_positions",
            torch.arange(self.contextual_seq_len),
            persistent=False,
        )
        self._position_embeddings_weight = torch.nn.Parameter(
            torch.empty(self.num_position_buckets, embedding_dim)
        )
        self._timestamp_embeddings_weight = torch.nn.Parameter(
            torch.empty(self.num_time_buckets + 1, embedding_dim)
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        lengths: torch.Tensor,
        timestamps: torch.Tensor,
        num_targets: torch.Tensor,
    ) -> torch.Tensor:
        max_seq_len = embeddings.shape[1]
        cols = self._token_positions[:max_seq_len]
        high = lengths - num_targets
        cols = high[:, None] - torch.clamp(cols, max=high[:, None])
        cols = cols + self.contextual_seq_len
        cols = torch.clamp(cols, max=self.num_position_buckets - 1)
        if self.contextual_seq_len:
            cols[:, : self.contextual_seq_len] = self._context_positions

        query_time = torch.gather(timestamps, 1, (lengths - 1).clamp_min(0).unsqueeze(1))
        time_buckets = (
            torch.sqrt((query_time - timestamps).clamp_min(1e-6) / 60.0)
            .int()
            .clamp(0, self.num_time_buckets)
        )
        return (
            embeddings * math.sqrt(embeddings.shape[-1])
            + self._position_embeddings_weight[cols]
            + self._timestamp_embeddings_weight[time_buckets]
        )


class _OutputPostprocessor(torch.nn.Module):
    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        embedding_dim = config.hidden_size
        self.register_buffer("_period_units", torch.tensor([[3600.0, 86400.0]]))
        self.register_buffer("_units_per_period", torch.tensor([[24.0, 7.0]]))
        self.register_buffer("_unit_real", torch.ones(1), persistent=False)
        self._time_feature_combiner = torch.nn.Linear(embedding_dim + 4, embedding_dim)
        self._layer_norm = LayerNorm(embedding_dim, eps=1e-5)

    def forward(
        self,
        embeddings: torch.Tensor,
        timestamps: torch.Tensor,
    ) -> torch.Tensor:
        units = torch.div(timestamps[..., None], self._period_units, rounding_mode="floor")
        elapsed = torch.remainder(units, self._units_per_period) / self._units_per_period * 6.28
        time_features = (
            torch.view_as_real(torch.polar(self._unit_real.float(), elapsed.float()))
            .flatten(-2)
            .to(embeddings.dtype)
        )
        return self._layer_norm(
            self._time_feature_combiner(torch.cat((embeddings, time_features), dim=-1))
        )
