# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Helpers for the dense HSTU ranking path.

These read the rank parameters of a request and turn model output into
candidate scores. The ModelRunner V2 hook wiring lives in the cuda/v2 patch
module and the kernel sequence folding lives in the HSTU attention backend.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from vllm.v1.outputs import LogprobsTensors, ModelRunnerOutput


@dataclass(frozen=True, slots=True)
class RankingBatch:
    """Ranking facts shared by the runner, models, and output handling."""

    candidate_num: tuple[int, ...]
    uids: tuple[int, ...]
    candidate_ranges: tuple[tuple[int, int], ...]


def ranking_candidate_num(params):
    value = params.get("candidate_num")
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError("Ranking candidate_num must contain exactly one value")
        value = value[0]
    if type(value) is not int or value <= 0:
        raise ValueError("Ranking candidate_num must be a positive integer")
    return value


def ranking_uids(params, *, user_vocab_size: int | None = None):
    value = params.get("uid")
    if not isinstance(value, list) or not value:
        raise ValueError("Ranking uid must be a non-empty list")
    if len(value) > 1:
        raise ValueError("Dense ranking supports at most 1 UID per request")
    uid = value[0]
    if type(uid) is not int:
        raise ValueError("Ranking uid entries must be integers")
    if user_vocab_size is not None and not 0 <= uid < user_vocab_size:
        raise ValueError(f"Ranking uid {uid} is outside the HSTU user table [0, {user_vocab_size})")
    return (uid,)


def ranking_request_params(sampling_params):
    extra_args = getattr(sampling_params, "extra_args", None)
    params = extra_args.get("gr_params") if isinstance(extra_args, dict) else None
    if not isinstance(params, dict):
        raise ValueError('Dense ranking requests require extra_args["gr_params"]')
    return params


def validate_ranking_sampling_params(sampling_params) -> None:
    if getattr(sampling_params, "max_tokens", None) != 1:
        raise ValueError("Dense ranking requests require max_tokens=1")
    if getattr(sampling_params, "prompt_logprobs", None) != 1:
        raise ValueError("Dense ranking requests require prompt_logprobs=1")
    if getattr(sampling_params, "prompt_logprob_token_ids", None) is not None:
        raise ValueError("Dense ranking does not support prompt_logprob_token_ids")
    if getattr(sampling_params, "prompt_logprob_start", None) not in (None, 0):
        raise ValueError("Dense ranking does not support a nonzero prompt_logprob_start")


def ranking_user_vocab_size(vllm_config) -> int:
    hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
    embedding_config = getattr(hf_config, "embedding_config", None)
    if not callable(embedding_config):
        raise ValueError("Dense ranking requires an HSTU model configuration")
    return int(embedding_config("user").vocab_size)


def build_candidate_ranking_output(
    candidate_ids: torch.Tensor,
    candidate_scores: torch.Tensor,
):
    """Fill both the selected and top-1 columns required by prompt_logprobs=1."""
    if candidate_ids.shape[0] != candidate_scores.shape[0]:
        raise ValueError("Candidate ids and scores must have the same row count")
    # The frontend decodes two tokens per row, then keys the row by token ID.
    # Duplicating the candidate preserves one entry with its original score.
    rows = candidate_ids.shape[0]
    return LogprobsTensors(
        logprob_token_ids=candidate_ids.to(torch.int32).reshape(rows, 1).repeat(1, 2),
        logprobs=candidate_scores.to(torch.float32).reshape(rows, 1).repeat(1, 2),
        selected_token_ranks=torch.zeros(
            rows,
            dtype=torch.int32,
            device=candidate_scores.device,
        ),
    )


def prompt_logprobs_to_cpu(prompt_logprobs):
    """Copy ranking prompt logprob tensors to CPU for synchronous consumers."""
    return {
        req_id: None
        if values is None
        else LogprobsTensors(
            logprob_token_ids=values.logprob_token_ids.cpu(),
            logprobs=values.logprobs.cpu(),
            selected_token_ranks=values.selected_token_ranks.cpu(),
        )
        for req_id, values in prompt_logprobs.items()
    }


def assemble_ranking_output(req_ids, prompt_logprobs):
    """Package per-request candidate scores into a ModelRunnerOutput."""
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=None,
        prompt_logprobs_dict=prompt_logprobs,
        kv_connector_output=None,
    )
