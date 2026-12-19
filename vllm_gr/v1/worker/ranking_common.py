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


def ranking_uids(params):
    value = params.get("uid")
    if not isinstance(value, list) or not value:
        raise ValueError("Ranking uid must be a non-empty list")
    return tuple(value)


def build_candidate_ranking_output(
    candidate_ids: torch.Tensor,
    candidate_scores: torch.Tensor,
):
    """Package already sliced candidate ids and scores for the scheduler."""
    if candidate_ids.shape[0] != candidate_scores.shape[0]:
        raise ValueError("Candidate ids and scores must have the same row count")
    ranking_values = candidate_scores.to(torch.float32)
    return LogprobsTensors(
        logprob_token_ids=candidate_ids,
        logprobs=ranking_values,
        selected_token_ranks=torch.zeros(
            ranking_values.shape[0],
            dtype=torch.int32,
            device=ranking_values.device,
        ),
    )


def assemble_ranking_output(req_ids, prompt_logprobs, kv_connector_output):
    """Package per-request candidate scores into a ModelRunnerOutput.

    Under async scheduling the caller wraps the result for a non-blocking
    device-to-host copy; that decision stays with the runner.
    """
    output = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=None,
        prompt_logprobs_dict=prompt_logprobs,
        kv_connector_output=kv_connector_output,
    )
    return output
