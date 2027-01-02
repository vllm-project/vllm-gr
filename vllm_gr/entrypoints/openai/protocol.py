# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Adapted from https://github.com/vllm-project/vllm

from collections.abc import Callable
from functools import wraps
from typing import Any

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError

from vllm_gr.sampling_params import BeamSearchParams

_REFUSES_EXCLUDED_SIDS = "_gr_refuses_excluded_sids"


def refuse_chat_excluded_sids(request: ChatCompletionRequest) -> None:
    """A flat list passes Chat's xargs schema; refuse it rather than ignore it."""
    if "excluded_sids" in (request.vllm_xargs or {}):
        raise VLLMValidationError(
            "excluded_sids is supported on completions only", parameter="vllm_xargs"
        )


def refusing_chat_excluded_sids(to_sampling_params: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap Chat's ``to_sampling_params`` so a request without Beam refuses the field too."""
    if getattr(to_sampling_params, _REFUSES_EXCLUDED_SIDS, False):
        return to_sampling_params

    @wraps(to_sampling_params)
    def chat_to_sampling_params(self: ChatCompletionRequest, *args: Any, **kwargs: Any) -> Any:
        refuse_chat_excluded_sids(self)
        return to_sampling_params(self, *args, **kwargs)

    setattr(chat_to_sampling_params, _REFUSES_EXCLUDED_SIDS, True)
    return chat_to_sampling_params


def refuses_chat_excluded_sids(to_sampling_params: Callable[..., Any]) -> bool:
    return getattr(to_sampling_params, _REFUSES_EXCLUDED_SIDS, False)


def to_beam_search_params(self, max_tokens: int, default_sampling_params: dict) -> BeamSearchParams:
    extra_args = self.vllm_xargs or {}
    if isinstance(self, ChatCompletionRequest):
        refuse_chat_excluded_sids(self)
    n = self.n if self.n is not None else 1
    if (temperature := self.temperature) is None:
        temperature = default_sampling_params.get(
            "temperature", self._DEFAULT_SAMPLING_PARAMS["temperature"]
        )
    return BeamSearchParams(
        beam_width=n,
        max_tokens=max_tokens,
        ignore_eos=self.ignore_eos,
        temperature=temperature,
        length_penalty=self.length_penalty,
        include_stop_str_in_output=self.include_stop_str_in_output,
        begin_token=extra_args.get("begin_token"),
        end_token=extra_args.get("end_token"),
        # Absent → None: the coordinator resolves the backend-appropriate
        # default (Trie: "fill"; Constraint Tables: None).
        catalog_strategy=extra_args.get("catalog_strategy"),
        dynamic_beam_widths=extra_args.get("dynamic_beam_widths"),
        result_width=extra_args.get("result_width"),
        per_parent_beam_widths=extra_args.get("per_parent_beam_widths"),
    )
