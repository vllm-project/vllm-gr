# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Inference-only dense HSTU model."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from itertools import islice
from typing import Any, Optional

import regex as re
import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.distributed import (
    divide,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.forward_context import (
    create_forward_context,
    get_forward_context,
    override_forward_context,
)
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
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState

from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.models.registry import get_model_attention_backend
from vllm_gr.v1.attention.backends.hstu_attn import (
    attach_hstu_attention_metadata,
    build_hstu_attention_metadata,
    get_query_start_loc,
)

logger = init_logger(__name__)


class _ProfileHSTUAttentionMetadata:
    """Placeholder metadata for profiling runs where attention is skipped."""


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
class RankingFeatures:
    """Padded feature tensors of one ranking batch, plus its packing indices.

    The scheduler hands over one flat token buffer; turning it into padded
    item, action and time features is a separate concern from running the
    layers, so it happens before the backbone. Item, category and action rows
    are max(lengths) wide, the time row also carries the leading context
    columns. ``token_index`` selects each row's valid ``model_lengths`` columns
    from that padded layout so the backbone sees requests packed back to back,
    the layout ``build_hstu_attention_metadata`` assumes; ``candidate_index``
    points into the packed sequence.
    """

    item_ids: torch.Tensor
    category_ids: torch.Tensor
    actions: torch.Tensor
    timestamps: torch.Tensor
    user_ids: torch.Tensor
    candidate_ids: torch.Tensor
    lengths: torch.Tensor
    model_lengths: torch.Tensor
    target_counts: torch.Tensor
    token_index: torch.Tensor
    candidate_index: torch.Tensor
    has_user_ids: bool = True


def _folded_lengths(qsl: list[int], candidate_num: list[int]) -> list[int]:
    lengths = []
    for index, count in enumerate(candidate_num):
        history_tokens = qsl[index + 1] - qsl[index] - count
        if history_tokens < 0 or history_tokens % 2:
            raise ValueError("HSTU history must be [item, action] pairs")
        lengths.append(history_tokens // 2 + count)
    return lengths


def preprocess_ranking_batch(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    qsl: list[int],
    candidate_num: list[int],
    user_ids: tuple[int, ...] | None,
    *,
    config: HSTUConfig,
    context_timestamps: torch.Tensor,
    device: torch.device,
) -> RankingFeatures:
    """Lay one ranking batch out as padded feature tensors.

    Callers must keep item ids inside the item table; out-of-range item ids
    are not wrapped here. Supplied user ids must contain one in-range id per
    request. When user ids are missing, index 0 is queried safely and the
    feature encoder zeroes that lookup so the user feature is absent.
    """

    if not candidate_num or any(type(count) is not int or count <= 0 for count in candidate_num):
        raise ValueError("HSTU candidate_num must contain positive integers")
    context_len = config.contextual_seq_len
    batch_size = len(candidate_num)
    lengths = _folded_lengths(qsl, candidate_num)
    model_lengths = [length + context_len for length in lengths]
    row_width = max(lengths)
    model_width = row_width + context_len

    # Item, category and action rows stay row_width wide: the input stage adds
    # the context row itself, the time row carries it explicitly.
    item_ids, category_ids, actions = input_ids.new_zeros(
        (3, batch_size, row_width), dtype=torch.long
    ).unbind(0)
    timestamps = input_ids.new_zeros((batch_size, model_width), dtype=torch.long)
    timestamps[:, :context_len] = context_timestamps.to(device=device)
    category_vocab = config.embedding_config("category").vocab_size
    user_vocab_size = config.embedding_config("user").vocab_size
    has_user_ids = user_ids is not None
    if user_ids is None:
        batch_user_ids = [0] * batch_size
    else:
        if len(user_ids) != batch_size:
            raise ValueError(f"HSTU received {len(user_ids)} user ids for {batch_size} requests")
        batch_user_ids = []
        for user_id in user_ids:
            if type(user_id) is not int or not 0 <= user_id < user_vocab_size:
                raise ValueError(f"HSTU user id {user_id!r} is outside [0, {user_vocab_size})")
            batch_user_ids.append(user_id)
    token_index: list[int] = []
    candidate_index: list[int] = []
    packed_start = 0

    for index, count in enumerate(candidate_num):
        start, end = qsl[index], qsl[index + 1]
        history = input_ids[start : end - count]
        history_items = history[0::2]
        history_actions = history[1::2]
        candidates = input_ids[end - count : end]

        length = lengths[index]
        history_count = history_items.numel()
        sequence_items = torch.cat((history_items, candidates))
        item_ids[index, :length] = sequence_items
        category_ids[index, :length] = sequence_items % category_vocab
        actions[index, :history_count] = (history_actions - config.input_item_vocab_size).clamp_min(
            0
        )
        timestamps[index, context_len : context_len + history_count] = positions[
            start : start + 2 * history_count : 2
        ]
        query_position = (
            timestamps[index, context_len + history_count - 1]
            if history_count
            else positions.new_zeros(())
        )
        timestamps[index, context_len + history_count : context_len + length] = query_position

        # Rows are packed back to back for the backbone, matching the layout
        # build_hstu_attention_metadata assumes; padding never reaches attention.
        row_base = index * model_width
        token_index.extend(range(row_base, row_base + model_lengths[index]))
        # Candidates sit at the tail of the row, context columns included.
        row = packed_start + model_lengths[index] - count
        candidate_index.extend(range(row, row + count))
        packed_start += model_lengths[index]

    return RankingFeatures(
        item_ids=item_ids,
        category_ids=category_ids,
        actions=actions,
        timestamps=timestamps,
        user_ids=torch.tensor(batch_user_ids, dtype=torch.long, device=device),
        candidate_ids=torch.cat(
            [
                input_ids[end - count : end]
                for end, count in zip(qsl[1:], candidate_num, strict=True)
            ]
        ),
        lengths=torch.tensor(lengths, dtype=torch.int32, device=device),
        model_lengths=torch.tensor(model_lengths, dtype=torch.int32, device=device),
        target_counts=torch.tensor(candidate_num, dtype=torch.int32, device=device),
        token_index=torch.tensor(token_index, dtype=torch.long, device=device),
        candidate_index=torch.tensor(candidate_index, dtype=torch.long, device=device),
        has_user_ids=has_user_ids,
    )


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
        # Keep the checkpoint's _multitask_module._prediction_module prefix.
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
        return layer_input + self._linear_proj(output)


class HSTUFeatureEncoder(torch.nn.Module):
    """Feature stage: padded ranking features to packed backbone inputs."""

    def __init__(
        self,
        embedding_collection: HSTUEmbedding,
        input_preprocessor: _InputPreprocessor,
        positional_encoder: _PositionalEncoder,
    ) -> None:
        super().__init__()
        self._embedding_collection = embedding_collection
        self._input_preprocessor = input_preprocessor
        self._positional_encoder = positional_encoder

    def forward(self, features: RankingFeatures) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the packed token sequence and its packed timestamps."""
        user_embeddings = self._embedding_collection.embed_users(features.user_ids)
        if not features.has_user_ids:
            user_embeddings = torch.zeros_like(user_embeddings)
        hidden_states = self._input_preprocessor(
            self._embedding_collection.embed_items(features.item_ids),
            self._embedding_collection.embed_categories(features.category_ids),
            features.actions,
            user_embeddings,
            features.lengths,
            features.target_counts,
        )
        hidden_states = self._positional_encoder(
            hidden_states,
            features.model_lengths,
            features.timestamps,
            features.target_counts,
        )
        # Keep each row's valid tokens only: padded columns stay out of the
        # backbone and out of attention.
        return (
            hidden_states.reshape(-1, hidden_states.shape[-1]).index_select(
                0, features.token_index
            ),
            features.timestamps.reshape(-1).index_select(0, features.token_index),
        )


class HSTUModel(torch.nn.Module):
    """The HSTU layer stack over one flat token sequence."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: HSTUConfig = vllm_config.model_config.hf_config
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda *, prefix: HSTUInferLayer(
                vllm_config=vllm_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states = layer(hidden_states)
        return hidden_states


class HSTURankingHead(torch.nn.Module):
    """Candidate states and timestamps to per-candidate user embeddings."""

    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        self._output_postprocessor = _OutputPostprocessor(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        flat_timestamps: torch.Tensor,
        features: RankingFeatures,
    ) -> torch.Tensor:
        candidates = hidden_states.index_select(0, features.candidate_index)
        timestamps = flat_timestamps.index_select(0, features.candidate_index)
        return self._output_postprocessor(candidates, timestamps)


_in_hstu_warmup = ContextVar("in_hstu_warmup", default=False)


def _wrap_warmup(helper: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(helper)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        token = _in_hstu_warmup.set(True)
        try:
            return helper(*args, **kwargs)
        finally:
            _in_hstu_warmup.reset(token)

    setattr(wrapped, "_hstu_warmup_context", _in_hstu_warmup)
    return wrapped


def _install_hstu_warmup_hooks() -> None:
    from vllm.v1.worker.gpu import warmup

    # vLLM 0.36 has no warmup flag. These helpers own all synthetic
    # forwards for kernel warmup and KV cache sizing, including cleanup.
    for name in (
        "_warmup_kernels",
        "run_mixed_prefill_decode_warmup",
        "run_context_prefill_warmup",
    ):
        helper = getattr(warmup, name)
        if getattr(helper, "_hstu_warmup_context", None) is not _in_hstu_warmup:
            setattr(warmup, name, _wrap_warmup(helper))


class HSTURankingModelState(DefaultModelState):
    """Adapt vLLM profiling and scheduler warmup to single-column ranking scores."""

    # HSTU builds ranking features from item and action IDs.
    supports_prompt_embeds = False

    _dummy_id = re.compile(r"req_[0-9]+_[0-9a-f]{16}")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        _install_hstu_warmup_hooks()

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        if _in_hstu_warmup.get() and new_req_data.sampling_params is not None:
            # V2 registers both the sampler and prompt logprobs after this hook.
            # Greedy sampling yields token 0 from a single score. Replace the
            # shared warmup params so neither worker requests vocabulary logits.
            new_req_data.sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=new_req_data.sampling_params.max_tokens,
                watermarking=False,
            )
        super().add_request(req_index, new_req_data)

    def prepare_inputs(self, input_batch: InputBatch, req_states: RequestState) -> dict[str, Any]:
        inputs: dict[str, Any] = super().prepare_inputs(input_batch, req_states)
        req_ids = input_batch.req_ids
        # Trust the active helper because real requests can reuse warmup IDs
        # when ID randomization is disabled. InputBatch.make_dummy separately
        # uses unregistered IDs even during autotuning with attention enabled.
        inputs["hstu_synthetic"] = bool(req_ids) and (
            _in_hstu_warmup.get()
            or all(
                self._dummy_id.fullmatch(rid) and rid not in req_states.req_id_to_index
                for rid in req_ids
            )
        )
        return inputs

    def dummy_sampler_run(self, sampler: Any, hidden_states: torch.Tensor) -> bool:
        """Skip the memory profiler's vocabulary-sized dummy sampler pass."""
        del sampler, hidden_states
        return True


def _is_profile_or_capture(input_ids: torch.Tensor) -> bool:
    """Recognize synthetic forwards that bypass the model state's prepare_inputs."""
    try:
        context = get_forward_context()
    except AssertionError:  # No vLLM forward context.
        return False
    if context.attn_metadata is None:  # Initial memory profile skips attention.
        return True
    padding = getattr(context, "is_padding", None)
    if padding is None or padding.dtype != torch.bool or padding.shape != input_ids.shape:
        return False
    # Capture and its eager warmup use all-padding inputs. Reading a device
    # scalar during capture would synchronize the stream.
    if padding.is_cuda and torch.cuda.is_current_stream_capturing():
        return True
    return padding.numel() > 0 and bool(padding.all())


class HSTUForCausalLM(torch.nn.Module):
    # The feature and head stages used to hang off the backbone, so existing
    # checkpoints still spell their weights with the backbone prefix.
    _moved_submodules = (
        ("model._input_preprocessor.", "_feature_encoder._input_preprocessor."),
        ("model._positional_encoder.", "_feature_encoder._positional_encoder."),
        ("model._output_postprocessor.", "_ranking_head._output_postprocessor."),
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if current_platform.device_type != "cuda":
            raise RuntimeError("dense HSTU ranking mode requires CUDA")
        if vllm_config.model_config.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("dense HSTU ranking mode requires float16 or bfloat16")
        self.config: HSTUConfig = vllm_config.model_config.hf_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.register_buffer(
            "_context_timestamps",
            torch.zeros(self.config.contextual_seq_len, dtype=torch.long),
            persistent=False,
        )
        self._embedding_collection = HSTUEmbedding(self.config)
        self._feature_encoder = HSTUFeatureEncoder(
            self._embedding_collection,
            _InputPreprocessor(self.config),
            _PositionalEncoder(self.config),
        )
        self.model = HSTUModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self._ranking_head = HSTURankingHead(self.config)
        self._dense_module = HSTUPredictionHead(self.config)

    @staticmethod
    def get_model_state_cls() -> type[DefaultModelState]:
        """Use the ranking state for profiling and scheduler warmup."""
        return HSTURankingModelState

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._embedding_collection.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        ranking_batch: Any = kwargs.get("ranking_batch")
        if ranking_batch is None:
            synthetic = kwargs.get("hstu_synthetic")
            if synthetic is None:
                synthetic = _is_profile_or_capture(input_ids)
            if synthetic is not True:
                raise ValueError("HSTU requires ranking_batch for real requests")
            return self._profile_ranking_forward(input_ids, positions)

        num_targets = list(ranking_batch.candidate_num)
        qsl = get_query_start_loc(
            get_forward_context().attn_metadata,
            len(num_targets),
        ).tolist()
        return self._run_ranking(
            input_ids,
            positions,
            qsl,
            num_targets,
            ranking_batch.uids,
        )

    def _run_ranking(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        qsl: list[int],
        num_targets: list[int],
        user_ids: tuple[int, ...] | None,
        *,
        output_tokens: int | None = None,
    ) -> torch.Tensor:
        forward_context = get_forward_context()
        features = preprocess_ranking_batch(
            input_ids,
            positions,
            qsl,
            num_targets,
            user_ids,
            config=self.config,
            context_timestamps=self._context_timestamps,
            device=input_ids.device,
        )
        attach_hstu_attention_metadata(
            forward_context.attn_metadata,
            build_hstu_attention_metadata(
                _folded_lengths(qsl, num_targets),
                num_targets,
                context_len=self.config.contextual_seq_len,
                device=input_ids.device,
            ),
        )

        hidden_states, flat_timestamps = self._feature_encoder(features)
        hidden_states = self.model(hidden_states)
        candidate_user_embeddings = self._ranking_head(hidden_states, flat_timestamps, features)
        scores = self._dense_module(
            candidate_user_embeddings,
            self._embedding_collection.embed_candidates(features.candidate_ids),
        )

        result = scores.new_zeros((output_tokens or input_ids.shape[0], 1))
        offset = 0
        for end, count in zip(qsl[1:], num_targets, strict=True):
            result[end - count : end] = scores[offset : offset + count]
            offset += count
        return result

    def _profile_ranking_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Run the worst-case padded ranking batches while vLLM profiles memory."""
        num_tokens = input_ids.shape[0]
        if num_tokens == 0:
            return input_ids.new_zeros((0, 1), dtype=self.model_config.dtype)
        result = None
        with override_forward_context(
            create_forward_context(_ProfileHSTUAttentionMetadata(), self.vllm_config)
        ):
            for qsl, num_targets in self._profile_ranking_geometries(num_tokens):
                profile_input_ids = input_ids.new_zeros(qsl[-1])
                profile_positions = positions.new_zeros(qsl[-1])
                result = self._run_ranking(
                    profile_input_ids,
                    profile_positions,
                    qsl,
                    num_targets,
                    (0,) * len(num_targets),
                    output_tokens=num_tokens,
                )
        assert result is not None
        return result

    def _profile_ranking_geometries(self, num_tokens: int) -> list[tuple[list[int], list[int]]]:
        """Return the padding- and packed-token-heavy worst-case layouts."""
        geometries = [self._profile_ranking_geometry(num_tokens)]
        batch_geometry = self._profile_batch_geometry(num_tokens)
        if batch_geometry != geometries[0]:
            geometries.append(batch_geometry)
        return geometries

    def _profile_max_request_tokens(self, num_tokens: int) -> int:
        max_model_len = getattr(self.model_config, "max_model_len", None)
        if max_model_len:
            return max(1, min(int(max_model_len), num_tokens))
        return num_tokens

    @staticmethod
    def _profile_layout(
        num_tokens: int, num_reqs: int, max_request_tokens: int
    ) -> tuple[list[int], list[int]]:
        """Reserve one candidate per request, then fill requests in order."""
        remaining = num_tokens - num_reqs
        qsl = [0]
        num_targets = []
        for _ in range(num_reqs):
            extra = min(remaining, max_request_tokens - 1)
            remaining -= extra
            num_targets.append(1 + extra)
            qsl.append(qsl[-1] + num_targets[-1])
        return qsl, num_targets

    def _profile_ranking_geometry(self, num_tokens: int) -> tuple[list[int], list[int]]:
        """Build a legal layout that maximizes padded activation work."""
        scheduler_config = getattr(self.vllm_config, "scheduler_config", None)
        max_num_seqs = getattr(scheduler_config, "max_num_seqs", 1) or 1
        max_num_seqs = max(1, min(int(max_num_seqs), num_tokens))
        max_request_tokens = self._profile_max_request_tokens(num_tokens)
        context_len = int(getattr(self.config, "contextual_seq_len", 0) or 0)
        best_num_reqs = 1
        best_score = -1
        for num_reqs in range(1, max_num_seqs + 1):
            long_tokens = min(max_request_tokens, num_tokens - num_reqs + 1)
            score = num_reqs * (long_tokens + context_len)
            if score >= best_score:
                best_score = score
                best_num_reqs = num_reqs

        return self._profile_layout(num_tokens, best_num_reqs, max_request_tokens)

    def _profile_batch_geometry(self, num_tokens: int) -> tuple[list[int], list[int]]:
        """Build a legal layout that maximizes packed tokens and candidates."""
        scheduler_config = getattr(self.vllm_config, "scheduler_config", None)
        max_num_seqs = getattr(scheduler_config, "max_num_seqs", 1) or 1
        num_reqs = max(1, min(int(max_num_seqs), num_tokens))
        max_request_tokens = self._profile_max_request_tokens(num_tokens)
        return self._profile_layout(num_tokens, num_reqs, max_request_tokens)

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
            for name, tensor in self.named_parameters():
                initialize_single_dummy_weight(tensor, name=name)
            return None

        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        renamed: dict[str, str] = {}
        for old_prefix, new_prefix in self._moved_submodules:
            for table in (params, buffers):
                for name, tensor in list(table.items()):
                    if not name.startswith(new_prefix):
                        continue
                    checkpoint_name = old_prefix + name[len(new_prefix) :]
                    table[checkpoint_name] = tensor
                    renamed[checkpoint_name] = name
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
                expected_shape = (sum(module.output_sizes), *param.shape[1:])
                if tuple(weight.shape) != expected_shape:
                    raise ValueError(
                        f"HSTU {name} expected shape {expected_shape}, got {tuple(weight.shape)}"
                    )
                shards = weight.chunk(len(module.output_sizes), dim=0)
                for shard_id, shard in enumerate(shards):
                    param.weight_loader(param, shard.contiguous(), shard_id)
            elif isinstance(module, RowParallelLinear) and tp_size > 1:
                expected_shape = (param.shape[0], module.input_size)
                if weight.shape != expected_shape:
                    raise ValueError(
                        f"HSTU {name} expected shape {expected_shape}, got {tuple(weight.shape)}"
                    )
                param.weight_loader(param, _repack_stu_output_weight(weight, tp_size))
            else:
                default_weight_loader(param, weight)
            loaded.add(name)

        # Report the names this module exposes, not the checkpoint spelling.
        loaded.update(renamed[name] for name in list(loaded) if name in renamed)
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
    if weight.ndim != 2 or weight.shape[1] % (groups * tp_size):
        raise ValueError(
            "HSTU output weight must be a matrix with input width divisible by "
            f"3 * tp_size ({groups * tp_size}), got shape {tuple(weight.shape)}"
        )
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

    def target_action_embedding(self) -> torch.Tensor:
        return self._target_action_embedding_table.view(1, 1, -1)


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
        self._user_embedding_min_length = config.task_config.user_embedding_min_length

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
        target_action = self._action_encoder.target_action_embedding()
        action_embeddings = torch.where(is_target[..., None], target_action, action_embeddings)
        output = output + self._action_embedding_mlp(action_embeddings)

        keep_user = (lengths >= self._user_embedding_min_length).unsqueeze(-1)
        user_embeddings = user_embeddings.masked_fill(~keep_user, 0)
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
        self.register_buffer("_period_units", torch.tensor([[3600, 86400]], dtype=torch.int64))
        self.register_buffer("_units_per_period", torch.tensor([[24, 7]], dtype=torch.int64))
        self.register_buffer("_unit_real", torch.ones(1, dtype=torch.float32), persistent=False)
        self._time_feature_combiner = torch.nn.Linear(embedding_dim + 4, embedding_dim)
        self._layer_norm = LayerNorm(embedding_dim, eps=1e-5)

    def forward(
        self,
        embeddings: torch.Tensor,
        timestamps: torch.Tensor,
    ) -> torch.Tensor:
        timestamps = timestamps.to(torch.int64)
        units = torch.div(timestamps[..., None], self._period_units, rounding_mode="floor")
        remainder = torch.remainder(units, self._units_per_period)
        elapsed = (
            remainder.to(torch.float32) / self._units_per_period.to(torch.float32) * 2.0 * math.pi
        )
        time_features = (
            torch.view_as_real(torch.polar(self._unit_real.float(), elapsed))
            .flatten(-2)
            .to(embeddings.dtype)
        )
        return self._layer_norm(
            self._time_feature_combiner(torch.cat((embeddings, time_features), dim=-1))
        )
