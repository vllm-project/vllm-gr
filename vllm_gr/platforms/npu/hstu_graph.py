# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Synchronous offline scoring of rectangular HSTU batches on Ascend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm_gr.models.hstu_features import (
    UniformHSTUFeatures,
    try_prepare_uniform_hstu_features,
)
from vllm_gr.models.hstu_tokens import validate_hstu_token_ids
from vllm_gr.v1.engine.ranking_output import make_ranking_prompt_logprobs

if TYPE_CHECKING:
    from vllm.logprobs import PromptLogprobs

Score = Callable[[UniformHSTUFeatures, torch.Tensor], torch.Tensor]
Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class _Capture:
    graph: Any
    stream: Any
    inputs: Inputs
    scores: torch.Tensor


class UniformHSTURanker:
    """Run a tensor-only HSTU scorer for one fixed batch layout.

    Each CPU row contains [item, action] pairs followed by a fixed number
    of candidates. The callback takes folded features and user IDs and
    returns [batch, candidates] scores in input order. It owns the model
    and attention metadata and must keep their storage stable during replay.

    One synchronous caller owns the ranker. Capture explicitly before
    serving, and close before changing weights or attention configuration.
    Use a separate ranker and attention metadata for each
    ``(batch_size, history_length, candidate_count)`` key. Different layouts
    can have the same packed width. Before selecting a ranker, check each
    row's history length and candidate count in the request metadata.
    Route mixed layouts to the general ranking path.

    Use the item embedding table size for ID validation and the model's separate
    input_item_vocab_size for the action offset when they differ.
    """

    def __init__(
        self,
        score: Score,
        *,
        batch_size: int,
        history_length: int,
        candidate_count: int,
        vocab_size: int,
        item_vocab_size: int,
        user_vocab_size: int,
        category_vocab_size: int,
        context_timestamps: torch.Tensor,
        input_item_vocab_size: int | None = None,
    ) -> None:
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Expected a positive HSTU batch size")
        if type(history_length) is not int or history_length < 0:
            raise ValueError("Expected a nonnegative HSTU history length")
        if type(candidate_count) is not int or not 0 < candidate_count <= 512:
            raise ValueError("Ascend HSTU requires 1 to 512 candidates per request")
        if input_item_vocab_size is None:
            input_item_vocab_size = item_vocab_size
        if any(
            type(n) is not int or n <= 0
            for n in (
                vocab_size,
                item_vocab_size,
                user_vocab_size,
                category_vocab_size,
                input_item_vocab_size,
            )
        ):
            raise ValueError("HSTU vocabulary sizes must be positive integers")
        if context_timestamps.shape != (1,) or context_timestamps.dtype != torch.long:
            raise ValueError("Expected one HSTU context timestamp")
        self._score = score
        self._shape = (batch_size, 2 * history_length + candidate_count)
        self._targets = candidate_count
        self._vocab = vocab_size
        self._items = item_vocab_size
        self._action_offset = input_item_vocab_size
        self._users = user_vocab_size
        self._categories = category_vocab_size
        self._context = context_timestamps
        self._capture: _Capture | None = None
        self.replays = 0

    def _validate(
        self, token_ids: torch.Tensor, positions: torch.Tensor, user_ids: torch.Tensor
    ) -> None:
        # Reusing the scorer with new row boundaries could make even an
        # eager call consume attention offsets for the wrong requests.
        if token_ids.shape != self._shape:
            raise ValueError(f"This HSTU scorer expects token IDs of shape {self._shape}")
        validate_hstu_token_ids(
            token_ids,
            vocab_size=self._vocab,
            item_vocab_size=self._items,
            candidate_count=self._targets,
        )
        if (
            positions.shape != token_ids.shape
            or user_ids.shape != (token_ids.shape[0],)
            or any(
                t.device.type != "cpu"
                or t.layout != torch.strided
                or t.is_nested
                or t.dtype not in (torch.int32, torch.long)
                for t in (positions, user_ids)
            )
        ):
            raise ValueError("Expected CPU positions matching token IDs and one user ID per row")
        low, high = torch.aminmax(user_ids)
        if low.item() < 0 or high.item() >= self._users:
            raise ValueError("HSTU user ID outside the user embedding table")

    def _to_device(self, inputs: Inputs) -> Inputs:
        device = self._context.device
        ids, positions, users = inputs
        return (
            ids.to(device, torch.long),
            positions.to(device, torch.long),
            users.to(device, torch.long),
        )

    def _forward(
        self, ids: torch.Tensor, positions: torch.Tensor, users: torch.Tensor
    ) -> torch.Tensor:
        batch, width = ids.shape
        features = try_prepare_uniform_hstu_features(
            ids.reshape(-1),
            positions.reshape(-1),
            range(0, (batch + 1) * width, width),
            [self._targets] * batch,
            item_vocab_size=self._action_offset,
            category_vocab_size=self._categories,
            context_timestamps=self._context,
        )
        if features is None:
            raise ValueError("Expected a rectangular HSTU batch with paired history tokens")
        scores = self._score(features, users)
        if (
            scores.shape != (batch, self._targets)
            or not scores.is_floating_point()
            or scores.device != ids.device
        ):
            raise ValueError("Expected one floating-point score per candidate on the input device")
        return scores

    @torch.inference_mode()
    def capture(
        self, token_ids: torch.Tensor, positions: torch.Tensor, user_ids: torch.Tensor
    ) -> None:
        """Warm up and capture one validated example on a side stream."""
        self._validate(token_ids, positions, user_ids)
        device = self._context.device
        if device.type != "npu" or self._capture is not None:
            raise RuntimeError("Capture needs an NPU and no active graph")
        serving = torch.npu.current_stream(device)
        inputs = self._to_device((token_ids, positions, user_ids))
        stream = torch.npu.Stream(device=device)
        stream.wait_stream(serving)
        with torch.npu.stream(stream):
            for _ in range(2):
                self._forward(*inputs)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                scores = self._forward(*inputs)
        serving.wait_stream(stream)
        self._capture = _Capture(graph, serving, inputs, scores)

    @torch.inference_mode()
    def rank(
        self, token_ids: torch.Tensor, positions: torch.Tensor, user_ids: torch.Tensor
    ) -> list[PromptLogprobs]:
        """Validate before transfer and materialize fresh per-request outputs."""
        self._validate(token_ids, positions, user_ids)
        inputs = (token_ids, positions, user_ids)
        capture = self._capture
        if capture is not None and torch.npu.current_stream(self._context.device) == capture.stream:
            # Stable device addresses, fresh contents even when a caller reuses
            # the same host tensors for the next batch.
            for dst, src in zip(capture.inputs, inputs, strict=True):
                dst.copy_(src)
            capture.graph.replay()
            self.replays += 1
            scores = capture.scores
        else:
            scores = self._forward(*self._to_device(inputs))

        candidates = token_ids[:, -self._targets :]
        # One synchronous batch transfer also fences the next replay. No
        # graph-owned tensor escapes to the caller.
        host_scores = scores.cpu().float()
        if not torch.isfinite(host_scores).all():
            raise ValueError("Expected finite HSTU candidate scores")
        return [
            make_ranking_prompt_logprobs(ids, row)
            for ids, row in zip(candidates, host_scores, strict=True)
        ]

    def close(self) -> None:
        """Release the captured storage and return to eager execution."""
        if self._capture is not None:
            self._capture.stream.synchronize()
            self._capture = None
