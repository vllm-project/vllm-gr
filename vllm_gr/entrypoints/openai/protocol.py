# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Adapted from https://github.com/vllm-project/vllm

from collections.abc import Callable, Mapping
from functools import wraps
from typing import Any

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError

from vllm_gr.sampling_params import BeamSearchParams

# excluded_sids, its near misses and the setting's name, compared without case, "-" or "_".
_EXCLUDED_SIDS_LIKE = frozenset(
    f"{verb}{sid}{tail}"
    for verb in ("exclude", "excluded")
    for sid in ("sid", "sids")
    for tail in ("", "list")
) | {"sidexclusion", "sidexclusions"}
_IGNORED = str.maketrans("", "", "-_")
# Far longer than any spelling above, even with separators; longer keys are never scanned.
_LONGEST_KEY = 64


def _like_excluded_sids(key: Any) -> bool:
    return (
        isinstance(key, str)
        and len(key) <= _LONGEST_KEY
        and key.translate(_IGNORED).lower() in _EXCLUDED_SIDS_LIKE
    )


def shown_key(key: str) -> str:
    return repr(key if len(key) <= _LONGEST_KEY else f"{key[:_LONGEST_KEY]}...")


def _holds_excluded_sids(fields: Mapping[str, Any]) -> bool:
    nested = fields.get("vllm_xargs")
    return any(map(_like_excluded_sids, fields)) or (
        isinstance(nested, Mapping) and any(map(_like_excluded_sids, nested))
    )


def misplaced_excluded_sids(
    extra: Mapping[str, Any] | None, xargs: Mapping[str, Any] | None
) -> str | None:
    """Name an excluded_sids a Beam request would otherwise lose, or return ``None``.

    ``extra`` holds the request's unknown top-level fields and ``xargs`` its ``vllm_xargs``.
    """
    for key, value in (extra or {}).items():
        if _like_excluded_sids(key):
            return f"{shown_key(key)} is not a request field; send excluded_sids inside vllm_xargs"
        # An SDK's extra_body pasted into the JSON body, for example.
        if isinstance(value, Mapping) and _holds_excluded_sids(value):
            return (
                f"{shown_key(key)} is not a request field; send vllm_xargs.excluded_sids at the "
                "top level of the body"
            )
    for key in xargs or {}:
        if key != "excluded_sids" and _like_excluded_sids(key):
            return f"vllm_xargs key {shown_key(key)} is not supported; the key is 'excluded_sids'"
    return None


_REFUSES_EXCLUDED_SIDS = "_gr_refuses_excluded_sids"


def refuse_chat_excluded_sids(request: ChatCompletionRequest) -> None:
    """Chat cannot apply a list: refuse one, or a near miss, rather than ignore it."""
    xargs = request.vllm_xargs or {}
    if "excluded_sids" in xargs or misplaced_excluded_sids(request.model_extra, xargs) is not None:
        raise VLLMValidationError("excluded_sids is supported on completions only")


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
